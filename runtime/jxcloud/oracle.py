"""Read the candidate instructions back and check the serialized bytes and register."""
from hashlib import sha256
from pathlib import Path
import json
import re
import struct
import subprocess

mask = (1 << 64) - 1
state = 0x123456789abcdef0
digest = sha256()
pattern = re.compile(rb"  0x([0-9a-f]{8})u, // instruction ([0-9]{7})\n")
count = 0
with Path("million_instruction_vm.cpp").open("rb") as source:
    for line in source:
        match = pattern.fullmatch(line)
        if match is None:
            continue
        if int(match[2]) != count:
            raise ValueError("instruction index gap")
        word = int(match[1], 16)
        digest.update(struct.pack("<I", word))
        op, arg = divmod(word, 1 << 30)
        if op == 0:
            state = (state + arg) & mask
        elif op == 1:
            state ^= arg
        elif op == 2:
            n = arg % 64
            state = ((state << n) | (state >> (64-n))) & mask
        else:
            state = (state - arg) & mask
        count += 1

actual = json.loads(subprocess.check_output(["./integrated"], timeout=45))
if (count != 1_000_000 or actual["instructions"] != count
        or actual["register"] != str(state) or actual["sha256"] != digest.hexdigest()
        or actual["blocks"] != 62 or actual["payload_bytes"] != count * 4
        or not actual["corruption_rejected"] or actual["swarm_rollbacks"] != 1):
    raise RuntimeError("C++ result disagrees with the expected run")
print("ORACLE PASS", json.dumps(actual))
