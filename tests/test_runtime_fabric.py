import struct
import sys
from pathlib import Path

import pytest
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from jarvisx import runtime_fabric as fabric
from jarvisx import temporal_rom


@pytest.fixture(scope="module")
def archive():
    # Public synthetic fixture; deliberately NOT a valid neural trajectory.
    master = bytes(range(32))
    manifest = fabric.PROFILE + bytes(32)
    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=manifest[8:],
               info=fabric.INFO).derive(master)
    cipher = AESGCM(key)
    parent = bytes(32)
    records = []
    frames = []
    for t in range(fabric.FRAMES):
        record = bytes([t % 256]) * fabric.WIDTH
        records.append(record)
        body = struct.pack("<Q", t) + record
        inner = (fabric.HEADER + fabric.INNER + temporal_rom.blocks(body + fabric.sha(body))
                 + fabric.IMAGE + b"\x3b")
        prefix = struct.pack("<QQ", t, t)
        payload = prefix + cipher.encrypt(t.to_bytes(12, "big"), inner,
                                          manifest + parent + prefix)
        frames.append(fabric.OUTER + temporal_rom.blocks(payload) + fabric.IMAGE)
        parent = fabric.sha(payload)
    header = fabric.HEADER + fabric.OUTER + temporal_rom.blocks(manifest)
    return master, header, tuple(frames), tuple(records)


def test_independent_native_decode(archive):
    key, header, frames, records = archive
    wire = header + b"".join(frames) + b"\x3b"
    assert fabric.decode_native(wire, key) == records
    portable = temporal_rom.encode(records)
    assert tuple(row[1] for row in temporal_rom.decode(portable)) == records
    assert fabric.sha(b"".join(records)).hex() != fabric.RAW_SHA


@pytest.mark.parametrize("fault", ["key", "tamper", "truncate", "trailing", "reorder", "missing"])
def test_reject_invalid_archive(archive, fault):
    key, header, frames, _ = archive
    wire = header + b"".join(frames) + b"\x3b"
    if fault == "key":
        key = bytes(32)
    elif fault == "tamper":
        wire = wire[:200] + bytes([wire[200] ^ 1]) + wire[201:]
    elif fault == "truncate":
        wire = wire[:-1]
    elif fault == "trailing":
        wire += b"\x00"
    elif fault == "reorder":
        wire = header + frames[1] + frames[0] + b"".join(frames[2:]) + b"\x3b"
    else:
        wire = header + b"".join(frames[:-1]) + b"\x3b"
    with pytest.raises((ValueError, InvalidTag)):
        fabric.decode_native(wire, key)


def test_parser_limits():
    with pytest.raises(ValueError, match="master key width"):
        fabric.decode_native(b"", b"short")
    with pytest.raises(ValueError, match="file budget"):
        fabric.Reader(bytes(fabric.CAP + 1))
    with pytest.raises(ValueError, match="extension budget"):
        fabric.Reader(fabric.OUTER + b"\x02ab\x00").extension(fabric.OUTER, 1)
    with pytest.raises(ValueError, match="truncated"):
        fabric.Reader(b"").take(1)


def test_native_invocation_and_missing_binary(tmp_path):
    assert fabric.run_native(Path(sys.executable), "-c", "print('ok')").strip() == "ok"
    with pytest.raises(FileNotFoundError):
        fabric.conformance(tmp_path / "missing")
