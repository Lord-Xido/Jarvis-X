"""Independent byte-level verification of generated artifacts."""
import csv
from pathlib import Path
import struct
import sys

def require(test, message):
    if not test:
        raise ValueError(message)

def fnv(data):
    h = 14695981039346656037
    for b in data:
        h = ((h ^ b) * 1099511628211) & ((1 << 64) - 1)
    return h

def morton(i):
    x, y, z = i & 7, (i >> 3) & 7, i >> 6
    return sum(((a >> k) & 1) << (3*k+j)
               for j, a in enumerate((x,y,z)) for k in range(3))

def decode(encoded):
    require(len(encoded) % 512 == 0, "tile alignment")
    result = bytearray()
    lanes = [morton(i) for i in range(512)]
    for pos in range(0, len(encoded), 512):
        tile = bytearray(encoded[pos+j] for j in lanes)
        for stride in (64, 8, 1):
            for i in range(512):
                if (i // stride) % 8:
                    tile[i] ^= tile[i-stride]
        result.extend(tile)
    return result

def main(root):
    with (root / "receipts.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 24, "frame count")
    for i, row in enumerate(rows):
        require(int(row["frame"]) == i and int(row["epoch"]) == i+1,
                "epoch recurrence")
        require(int(row["steps"]) == 16, "dual VM steps")
        require(int(row["phase_mod256"]) == 3, "phase")
        raw = (root / f"frame_{i:03d}.ppm").read_bytes()
        header = b"P6\n640 400\n255\n"
        require(raw.startswith(header) and len(raw) == len(header)+768000,
                "PPM shape")
        require(fnv(raw[len(header):]) == int(row["rgb_fnv64"], 16),
                f"RGB digest mismatch: {i}")
    expected = {"text":30, "image":192, "audio":1536, "video":4608, "geometry":64}
    with (root / "objects.csv").open(newline="") as f:
        objects = list(csv.DictReader(f))
    require(len(objects) == len(expected), "modality count")
    require({r["type"] for r in objects} == set(expected), "modality identities")
    for row in objects:
        name = row["type"]
        raw = (root / (name+".raw")).read_bytes()
        require(len(raw) == expected[name] == int(row["bytes"]), "object size")
        require(fnv(raw) == int(row["fnv64"], 16), "object hash")
        require(all(0 <= int(row[a]) < 10**12 for a in "xyz"), "coordinates")
    code = (root / "program.bin").read_bytes()
    require(len(code) == 96, "bytecode size")
    instructions = list(struct.iter_unpack("<BBBBQ", code))
    require([i[0] for i in instructions] == [17,16,0,0,15,14,18,19], "opcode sequence")
    require(all(max(i[1:4]) < 16 for i in instructions), "register bounds")
    sample = (root / "sample_decoded.bin").read_bytes()
    require(len(sample) == 512 and
            decode((root / "sample_encoded.bin").read_bytes()) == sample,
            "sample tile")
    raw = (root / "final_raw.bin").read_bytes()
    restored = decode((root / "final_encoded.bin").read_bytes())
    require(len(raw) == 2823456 and restored[:len(raw)] == raw
            and not any(restored[len(raw):]), "final snapshot inverse")
    require(fnv(raw) == int(rows[-1]["state_fnv64"], 16), "final snapshot hash")
    print("PASS: 24 RGB hashes; 5 typed objects; 8 instructions; tile and snapshot reconstruction")

if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "run"))
