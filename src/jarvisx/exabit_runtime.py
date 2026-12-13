"""ADR-016 candidate-first adapter for the InwardCore1M file data plane."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

PROFILE = {
    "profile_id": "InwardCore1M",
    "coordinate_domain": [1000000] * 3,
    "address_mapping": "Morton60",
    "boundary_semantics": "shard-local causal; no cross-shard ANN state",
    "materialization_unit_bits": 32768,
    "serialization_order": "lexicographic shard origins; Morton lanes",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def transact(engine, operation, source, destination, max_bytes=64 * 1024 * 1024):
    """Stage an immutable input snapshot, verify and promote one output file."""
    source, destination = Path(source), Path(destination)
    engine = Path(engine).resolve(strict=True)
    if operation not in {"encode", "decode"} or max_bytes < 0:
        raise ValueError("invalid policy")
    if source.resolve() == destination.resolve() or (
        destination.exists() and source.samefile(destination)
    ):
        raise ValueError("source and destination must differ")
    before = digest(destination) if destination.exists() else None
    with tempfile.TemporaryDirectory(prefix=".jx-stage-", dir=destination.parent) as folder:
        snapshot, candidate, replay = (Path(folder) / p for p in ("input", "candidate", "replay"))
        limit = max_bytes if operation == "encode" else max_bytes + 56 * ((max_bytes + 4095) // 4096) + 16
        with source.open("rb") as i, snapshot.open("wb") as o:
            remaining = limit
            while True:
                block = i.read(min(65536, remaining + 1))
                if len(block) > remaining:
                    raise ValueError("input exceeds resource policy")
                if not block:
                    break
                o.write(block)
                remaining -= len(block)
        if operation == "decode":
            with snapshot.open("rb") as f:
                header = f.read(16)
            if len(header) != 16 or header[:8] != b"JXEX1\0\0\0" or int.from_bytes(header[8:], "little") > max_bytes:
                raise ValueError("invalid archive or declared output exceeds policy")
        def invoke(op, src, dst):
            p = subprocess.run([str(engine), op, str(src), str(dst)], check=True, capture_output=True, text=True, timeout=300)
            receipt = json.loads(p.stdout)
            if receipt.get("status") != "COMMIT":
                raise ValueError("backend did not commit candidate")
            return receipt
        stats = invoke(operation, snapshot, candidate)
        if operation == "encode":
            invoke("decode", candidate, replay)
            if digest(replay) != digest(snapshot):
                raise ValueError("independent replay mismatch")
        receipt = {
            "backend": "JXEX1", "geometry": PROFILE,
            "input_sha256": digest(snapshot), "prior_output_sha256": before,
            "candidate_sha256": digest(candidate), "model_scope": "reset per shard",
            "runtime_policy": {"max_bytes": max_bytes, "timeout_per_call_s": 300},
            "evidence": {"codec_integrity": "passed", "independent_encode_replay": "passed" if operation == "encode" else "not-applicable", "external_correspondence": "not-applicable"},
            "stats": stats, "decision": "COMMIT",
        }
        # Reject if another writer changed the authoritative output during staging.
        if (digest(destination) if destination.exists() else None) != before:
            raise ValueError("destination changed during transaction")
        os.replace(candidate, destination)
        return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", required=True)
    p.add_argument("--max-bytes", type=int, default=64 * 1024 * 1024)
    p.add_argument("operation", choices=("encode", "decode"))
    p.add_argument("source")
    p.add_argument("destination")
    a = p.parse_args()
    try:
        print(json.dumps(transact(a.engine, a.operation, a.source, a.destination, a.max_bytes), sort_keys=True))
        return 0
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        print(json.dumps({"decision": "ROLLBACK", "error": str(e)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
