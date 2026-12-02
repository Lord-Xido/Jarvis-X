"""Bounded cross-runtime conformance; local trusted executable only."""
from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from jarvisx import temporal_rom

FRAMES = 1200
ACTIVE = 512
WIDTH = 576
CAP = 32 * 1024 * 1024
RAW_SHA = "65edefd3f66322630d5cef1b8e7cf379ff0c1703bdd8f5b4695db5b1c11c178b"
FINAL_SHA = "89000b71492522666f9b49654ed358b03bd2009757ccf3c026eb8ae5ce682463"
OUTER = b"\x21\xff\x0bJXONNAT0001"
INNER = b"\x21\xff\x0bJXINNAT0001"
PROFILE = b"JXN1\x00\x00\x04\xb0"
INFO = b"JXONNAT0001 AES-256-GCM"
HEADER = temporal_rom.HEADER
IMAGE = temporal_rom.IMAGE


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


class Reader:
    def __init__(self, data: bytes) -> None:
        require(len(data) <= CAP, "file budget")
        self.data = data
        self.pos = 0

    def take(self, count: int) -> bytes:
        require(0 <= count <= len(self.data) - self.pos, "truncated")
        result = self.data[self.pos : self.pos + count]
        self.pos += count
        return result

    def expect(self, value: bytes) -> None:
        require(self.take(len(value)) == value, "GIF profile")

    def extension(self, tag: bytes, cap: int) -> bytes:
        self.expect(tag)
        out = bytearray()
        while True:
            n = self.take(1)[0]
            if not n:
                return bytes(out)
            require(len(out) + n <= cap, "extension budget")
            out.extend(self.take(n))

    def finish(self) -> None:
        self.expect(b"\x3b")
        require(self.pos == len(self.data), "trailing bytes")


def sha(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def decode_native(data: bytes, master: bytes) -> tuple[bytes, ...]:
    """Authenticate all frames before returning; not a semantic swarm verifier."""
    require(len(master) == 32, "master key width")
    reader = Reader(data)
    reader.expect(HEADER)
    manifest = reader.extension(OUTER, 40)
    require(len(manifest) == 40 and manifest[:8] == PROFILE, "manifest")
    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=manifest[8:], info=INFO).derive(master)
    cipher = AESGCM(key)
    parent = bytes(32)
    next_seq = 0
    records: list[bytes] = []
    for t in range(FRAMES):
        payload = reader.extension(OUTER, 4096)
        reader.expect(IMAGE)
        require(len(payload) >= 32, "outer record size")
        frame, seq = struct.unpack_from("<QQ", payload)
        require(frame == t and next_seq <= seq < 2 * FRAMES, "outer lineage")
        inner = Reader(cipher.decrypt(seq.to_bytes(12, "big"), payload[16:],
                                      manifest + parent + payload[:16]))
        inner.expect(HEADER)
        record = inner.extension(INNER, WIDTH + 40)
        inner.expect(IMAGE)
        inner.finish()
        require(len(record) == WIDTH + 40, "inner width")
        require(struct.unpack_from("<Q", record)[0] == t, "inner index")
        require(sha(record[:-32]) == record[-32:], "inner digest")
        records.append(record[8:-32])
        parent = sha(payload)
        next_seq = seq + 1
    reader.finish()
    return tuple(records)


def run_native(executable: Path, *args: str) -> str:
    result = subprocess.run([str(executable), *args], check=True, capture_output=True,
                            text=True, timeout=120)
    return result.stdout


def conformance(executable: Path) -> dict[str, object]:
    """Require native semantic replay plus independent Python authenticated decoding."""
    executable = executable.resolve(strict=True)
    require(executable.is_file(), "native executable required")
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="jarvisx-fabric-") as tmp:
        root = Path(tmp)
        master = os.urandom(32)
        key = root / "key.bin"
        with os.fdopen(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            f.write(master)
        archive = root / "native.gif"
        run_native(executable, "--emit", str(archive), str(key))
        native = run_native(executable, "--verify", str(archive), str(key))
        require(f"raw_sha256={RAW_SHA}" in native.splitlines(), "native raw digest")
        require(f"final_sha256={FINAL_SHA}" in native.splitlines(), "native final digest")
        data = temporal_rom.bounded_read(archive, CAP)
        records = decode_native(data, master)
        raw = b"".join(records)
        require(len(raw) == FRAMES * WIDTH and sha(raw).hex() == RAW_SHA, "raw trajectory")
        # This codec contains plaintext transition records, not full state snapshots.
        # Keep it in memory and never publish the ephemeral key or plaintext archive.
        portable = temporal_rom.encode(records)
        decoded = list(temporal_rom.decode(portable))
        require(tuple(row[1] for row in decoded) == records, "portable reconstruction")
        portable_root = bytes(decoded[-1][2])
        require(len(list(temporal_rom.decode(portable, expected_root=portable_root))) == FRAMES,
                "portable root")
        return {
            "schema": "jarvisx.fabric.conformance.v1",
            "scope": "bounded binary swarm transition records",
            "native_profile": "JXONNAT0001",
            "portable_profile": "JXSTATE0001",
            "frames": FRAMES,
            "active_engines": ACTIVE,
            "transitions": ACTIVE * (FRAMES - 1),
            "logical_axis_decimal_exponent": 2000000000000,
            "raw_bytes": len(raw),
            "raw_sha256": RAW_SHA,
            "final_state_sha256": FINAL_SHA,
            "native_archive_sha256": sha(data).hex(),
            "native_archive_bytes": len(data),
            "portable_bytes": len(portable),
            "portable_root": portable_root.hex(),
            "native_semantic_replay": True,
            "independent_authentication": True,
            "exact_portable_record_recovery": True,
            "authority": "conformance_only",
            "seconds": time.perf_counter() - start,
        }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(conformance(args.native), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
