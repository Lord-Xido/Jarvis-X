#!/usr/bin/env python3
"""Bounded runtime orchestration. Embedded code is never executed."""
import argparse
import hashlib
import json
import pathlib
import subprocess
import tempfile
import time

import fitz
import JARVIS_X_million_engine as outer
import omega3_pdf_fs as inner

def invoke(vm, *args):
    subprocess.run([str(vm), *map(str, args)], check=True, timeout=300,
                   stdout=subprocess.DEVNULL)

def execute(vm, genome, directory):
    with fitz.open(stream=genome, filetype="pdf") as doc:
        archive = inner.attachment(doc, "full.o3", inner.CAP + 32768 * 13 + 52)
    original = directory / "original.o3"
    payload = directory / "payload.bin"
    candidate = directory / "candidate.o3"
    restored = directory / "restored.bin"
    original.write_bytes(archive)
    invoke(vm, "decode", original, payload)
    invoke(vm, "encode", payload, candidate, directory / "trace.csv")
    invoke(vm, "decode", candidate, restored)
    digest = inner.filehash(payload)
    if payload.stat().st_size != restored.stat().st_size or digest != inner.filehash(restored):
        raise ValueError("runtime round-trip rejected")
    # Hash plus direct streaming equality, without retaining both volumes in RAM.
    with payload.open("rb") as a, restored.open("rb") as b:
        while True:
            x, y = a.read(1 << 20), b.read(1 << 20)
            if x != y:
                raise ValueError("runtime byte mismatch")
            if not x:
                break
    return {"payload_sha256": digest, "payload_bytes": payload.stat().st_size,
            "encoded_bytes": candidate.stat().st_size}

def run(rom, vm, ids, reuse=True):
    if not 1 <= len(ids) <= 64 or len(set(ids)) != len(ids) or any(not 0 <= i < 1000000 for i in ids):
        raise ValueError("require 1 to 64 distinct IDs in 0..999999")
    vm = pathlib.Path(vm).resolve(strict=True)
    # Trusted operator-provided executable; no compilation or execution from PDFs.
    verified = outer.verify(rom)
    executable_sha = inner.filehash(vm)
    cache, results = {}, []
    executed = 0
    started = time.perf_counter()
    with fitz.open(rom) as doc:
        manifest, base, _ = outer.load(doc)
        for ident in ids:
            genome = outer.resolve(doc, manifest, base, ident)
            identity = hashlib.sha256(genome).hexdigest()
            key = (identity, executable_sha)
            hit = reuse and key in cache
            if hit:
                receipt = cache[key]
            else:
                with tempfile.TemporaryDirectory() as tmp:
                    receipt = execute(vm, genome, pathlib.Path(tmp))
                executed += 1
                if reuse:
                    cache[key] = receipt
            results.append({"id": ident, "genome_sha256": identity, "reused": hit, **receipt})
    if inner.filehash(vm) != executable_sha:
        raise ValueError("VM changed during execution")
    return {"addresses_verified": verified["addresses_verified"], "requested": len(ids),
            "physical_runtime_roundtrips": executed, "reused": len(ids)-executed,
            "elapsed_seconds_excluding_master_verification": time.perf_counter()-started,
            "vm_sha256": executable_sha, "results": results}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rom")
    p.add_argument("vm")
    p.add_argument("ids", nargs="+", type=int)
    p.add_argument("--no-reuse", action="store_true")
    args = p.parse_args()
    print(json.dumps(run(args.rom, args.vm, args.ids, not args.no_reuse), indent=2))

if __name__ == "__main__":
    main()
