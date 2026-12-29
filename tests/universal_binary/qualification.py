#!/usr/bin/env python3
"""Bounded repeated wall-time benchmark. No speedup claims or benchmark certification."""
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import tempfile
import time

EXE = Path("build/jx3d_media").resolve()
SIZE = 16 * 1024 * 1024
REPEATS = 5

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def run(*args):
    start = time.perf_counter_ns()
    subprocess.run(args, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return (time.perf_counter_ns() - start) / 1e9

def stats(samples):
    return {"samples_s": samples, "median_s": statistics.median(samples),
            "min_s": min(samples), "max_s": max(samples),
            "median_MiB_s": SIZE / (1024 * 1024) / statistics.median(samples)}

result = {"note": "Five process-level repetitions per operation; OS cache and shared-runner effects remain uncontrolled.",
          "environment": {"platform": platform.platform(), "python": platform.python_version(),
                          "cpu_count": os.cpu_count(), "bytes_per_case": SIZE, "repetitions": REPEATS},
          "cases": []}
with tempfile.TemporaryDirectory(prefix="jx3d-qual-") as td:
    root = Path(td)
    for kind in ("uniform", "random"):
        source = root / "input.bin"
        if kind == "uniform":
            source.write_bytes(b"Q" * SIZE)
        else:
            rng = random.Random(20261229)
            with source.open("wb") as out:
                for _ in range(SIZE // (1 << 20)):
                    out.write(rng.randbytes(1 << 20))
        original_hash = digest(source)
        measurements = {k: [] for k in ("copy", "encode", "verify", "decode")}
        encoded_sizes = []
        for i in range(REPEATS):
            copy = root / f"{kind}-{i}.copy"
            stream = root / f"{kind}-{i}.jxtb"
            restored = root / f"{kind}-{i}.restored"
            measurements["copy"].append(run("cp", str(source), str(copy)))
            measurements["encode"].append(run(str(EXE), "encode", str(source), str(stream)))
            measurements["verify"].append(run(str(EXE), "verify", str(stream), str(source)))
            measurements["decode"].append(run(str(EXE), "decode", str(stream), str(restored)))
            assert digest(copy) == digest(restored) == original_hash, "byte-exact mismatch"
            encoded_sizes.append(stream.stat().st_size)
        assert len(set(encoded_sizes)) == 1, "nondeterministic encoded size"
        result["cases"].append({"kind": kind, "sha256": original_hash,
                                "encoded_bytes": encoded_sizes[0],
                                "operations": {k: stats(v) for k, v in measurements.items()}})
print(json.dumps(result, indent=2))
