#!/usr/bin/env python3
"""Deterministic bounded-memory 1 GiB binary fixtures, including high entropy."""
import argparse
import hashlib
from pathlib import Path

MIB = 1 << 20
def main():
    p=argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--mib", type=int, default=1024)
    p.add_argument("--mode", choices=["pattern","pseudorandom"], required=True)
    a=p.parse_args()
    if not 1 <= a.mib <= 1024: p.error("mib must be in [1,1024]")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256()
    pattern=bytes(range(256))*4096
    with a.output.open("xb") as f:
        for i in range(a.mib):
            if a.mode=="pattern": block=pattern
            else:
                # SHAKE256 expands a unique counter per MiB into deterministic bytes.
                block=hashlib.shake_256(b"JARVIS-X-1GiB-v1"+i.to_bytes(8,"little")).digest(MIB)
            f.write(block)
            digest.update(block)
    assert a.output.stat().st_size == a.mib*MIB
    print(f"mode={a.mode} bytes={a.mib*MIB} sha256={digest.hexdigest()}",flush=True)
if __name__=="__main__": main()
