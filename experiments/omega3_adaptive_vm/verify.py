"""Independent matrix and PNG restart checks for the adaptive VM demo."""
from pathlib import Path
import hashlib
import struct
import subprocess
import numpy as np
from PIL import Image

p = Path(__file__).resolve().parent
results = dict(line.split("=", 1) for line in (p / "results.txt").read_text().splitlines())
assert results["status"] == "PASS"
assert results["resume_exact"] == "PASS"
for key in ("steps", "row_checks", "ann_checks", "pixel_checks"):
    assert int(results[key]) == 1_000_000, key

for name in ("checkpoint", "final"):
    data = (p / f"{name}.rgbdata").read_bytes()
    assert hashlib.sha256(data).hexdigest() == results[f"{name}_sha256"]
    payload = struct.pack("<Q", len(data)) + data
    width = 1024
    height = (len(payload) + width * 3 - 1) // (width * 3)
    path = p / f"{name}_state.png"
    Image.frombytes("RGB", (width, height), payload.ljust(width * height * 3, b"\0")).save(path)
    with Image.open(path) as im:
        assert im.mode == "RGB"
        raw = im.tobytes()
    size = struct.unpack_from("<Q", raw)[0]
    assert size == len(data)
    decoded = raw[8:8 + size]
    assert decoded == data
    if name == "checkpoint":
        (p / "decoded_checkpoint.rgbdata").write_bytes(decoded)

resumed = subprocess.check_output(
    [str(p / "engine"), "--resume", str(p / "decoded_checkpoint.rgbdata")],
    cwd=p, text=True,
).strip()
assert resumed == results["final_sha256"]

raw = np.fromfile(p / "cases.bin", dtype=np.uint8).reshape(-1, 195)
assert len(raw) == 8192
rgb = raw[:, :192].reshape(-1, 8, 8, 3)
a, b, c = (rgb[:, :, :, k].astype(np.int32) for k in range(3))
i, j, s = raw[:, 192:].T.astype(np.int32)
idx = np.arange(len(raw))
a[idx, i, j] = (a[idx, i, j] + c[idx, i, j] + s) % 17
actual = np.stack((a, b, (a @ b) % 17), axis=-1).astype(np.uint8)
reference = np.fromfile(p / "reference.bin", dtype=np.uint8).reshape(-1, 8, 8, 3)
assert np.array_equal(actual, reference)
print("PASS: 8192 NumPy matrix cases; PNG round trip; exact independent checkpoint resume")
