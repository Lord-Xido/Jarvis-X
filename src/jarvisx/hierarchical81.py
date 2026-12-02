"""Bounded 81-bit native conformance, not a VM authority grant."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

from jarvisx.runtime_fabric import require, run_native

ROOT = "a11594c73f6a1b88d5ec2f60e2d1347d28dfbb4af2c3b6c26209a1c34b7b9238"
PROGRAM = bytes.fromhex("626366655052535455686959")
FLIPS = (101177626, 54718382, 31513643, 18040819)
CAP = 200 * 1024 * 1024


def fields(line: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for word in line.split():
        name, sep, value = word.partition("=")
        if sep:
            require(name not in result, "duplicate receipt field")
            result[name] = value
    return result


def check_transcript(emission: str, replay: str) -> None:
    rows = [fields(line) for line in emission.splitlines()]
    steps = [r for r in rows if "step" in r]
    require(len(steps) == 4, "generation count")
    for i, (row, flips) in enumerate(zip(steps, FLIPS), 1):
        require(row.get("step") == str(i) and row.get("flips") == str(flips),
                "generation evidence")
    counts = [r for r in rows if "updates" in r]
    require(len(counts) == 1, "counts evidence")
    expected = {"active_positions": "268435456", "updates": "1073741824",
                "tile_records": "32768", "scalar_mismatches": "0",
                "total_flips": str(sum(FLIPS))}
    require(all(counts[0].get(k) == v for k, v in expected.items()), "counts mismatch")
    require(any(r.get("address_tests") == "100001" and r.get("truth_tests") == "2048"
                for r in rows), "address/truth evidence")
    faults = [r for r in rows if "fault_at" in r]
    require(len(faults) == 2 and
            [(r.get("fault_at"), r.get("type"), r.get("rollback")) for r in faults] ==
            [("0", "ciphertext", "PASS"), ("1", "authenticated_invalid_residual", "PASS")],
            "rollback evidence")
    require(any(all(r.get(k) == "PASS" for k in
                    ("wrong_key", "tamper", "truncated", "trailing", "program_reject"))
                for r in rows), "negative-test evidence")
    require(any(r.get("final_sha256") == ROOT for r in rows), "emission root")
    final = fields(replay)
    require(final.get("verified_steps") == "4" and final.get("flips") == str(sum(FLIPS))
            and final.get("final_sha256") == ROOT, "independent-process replay root")


def conformance(executable: Path) -> dict[str, object]:
    executable = executable.resolve(strict=True)
    require(executable.is_file(), "trusted native executable required")
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="jarvisx-81-") as tmp:
        root = Path(tmp)
        key = root / "ephemeral.key"
        with os.fdopen(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            stream.write(os.urandom(32))
        archive = root / "swarm.gif"
        emission = run_native(executable, "emit", str(archive), str(key), str(root))
        replay = run_native(executable, "verify", str(archive), str(key))
        check_transcript(emission, replay)
        code = (root / "program.bin").read_bytes()
        require(code == b"".join(bytes(7) + bytes([op]) for op in PROGRAM), "microprogram")
        size = archive.stat().st_size
        require(0 < size <= CAP, "archive size")
        digest = hashlib.sha256()
        with archive.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return {
            "schema": "jarvisx.hierarchical81.conformance.v1",
            "geometry": "toroidal-2^27-per-axis",
            "logical_positions": str(2**81),
            "resident_regions": 2,
            "active_positions": 2**28,
            "generations": 4,
            "updates": 2**30,
            "tile_records": 32768,
            "flips": sum(FLIPS),
            "scalar_mismatches": 0,
            "archive_bytes": size,
            "archive_sha256": digest.hexdigest(),
            "final_state_sha256": ROOT,
            "program_sha256": hashlib.sha256(code).hexdigest(),
            "profile": "JX81OU00001",
            "authority": "conformance_only",
            "seconds": time.perf_counter() - start,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(conformance(args.native), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
