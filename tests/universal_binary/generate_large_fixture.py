#!/usr/bin/env python3
"""Generate a bounded physical binary file without holding it in RAM."""
import argparse
import hashlib
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--mib", type=int, default=256)
    a = p.parse_args()
    if not 1 <= a.mib <= 1024:
        p.error("--mib must be in [1, 1024]")
    block = bytes(range(256)) * 4096
    h = hashlib.sha256()
    with a.output.open("wb") as f:
        for _ in range(a.mib):
            f.write(block)
            h.update(block)
    print(f"bytes={a.output.stat().st_size} sha256={h.hexdigest()}")
if __name__ == "__main__":
    main()
