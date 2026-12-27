#!/usr/bin/env python3
"""Bounded cloud reference for 3D ROM/RAM reversible codec optimisation."""
import argparse, csv, hashlib, json, pathlib, random, time, zlib

N = 1_000_000
def xyz(n):
    if not 0 <= n < N: raise ValueError("address outside 100^3")
    return n % 100, (n // 100) % 100, n // 10000
def index(x,y,z):
    if not all(0 <= v < 100 for v in (x,y,z)): raise ValueError("coordinate outside 100^3")
    return x + 100*y + 10000*z
def encode(raw, codec):
    return raw if codec == "raw" else zlib.compress(raw, codec)
def decode(blob, codec):
    return blob if codec == "raw" else zlib.decompress(blob)
def run(out, iterations=1000):
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0x3D2026)
    # Synthetic workload, not the user's million-line C++ source.
    raw = b"".join((f"line {i:07d}: voxel={xyz(i)}\n".encode()) for i in range(25000))
    source_hash = hashlib.sha256(raw).hexdigest()
    best_codec, best_blob = "raw", raw
    commits = rollbacks = 0
    start = time.perf_counter()
    with (out/"iterations.csv").open("w", newline="") as f:
        w=csv.writer(f)
        w.writerow(["iteration","codec","candidate_bytes","best_bytes","accepted","roundtrip","address_checks"])
        for t in range(iterations):
            codec = [1,6,9,"raw"][t % 4]
            candidate = encode(raw, codec)
            verified = decode(candidate, codec) == raw
            address_checks = 0
            for _ in range(1000):
                n=rng.randrange(N)
                if index(*xyz(n)) != n: raise AssertionError("coordinate inverse failed")
                address_checks += 1
            if not verified: raise AssertionError("codec inverse failed")
            accept = len(candidate) < len(best_blob)
            if accept:
                best_codec,best_blob=codec,candidate
                commits+=1
            else: rollbacks+=1
            w.writerow([t+1,str(codec),len(candidate),len(best_blob),int(accept),int(verified),address_checks])
    assert decode(best_blob,best_codec)==raw
    summary={"iterations":iterations,"commits":commits,"rollbacks":rollbacks,
      "address_checks":iterations*1000,"source_bytes":len(raw),
      "source_sha256":source_hash,"best_codec":str(best_codec),
      "best_bytes":len(best_blob),"elapsed_seconds":round(time.perf_counter()-start,3),
      "source_kind":"synthetic bounded workload","verification":"PASS"}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    (out/"best.bin").write_bytes(best_blob)
    print(json.dumps(summary,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="artifacts/3d-romram")
    p.add_argument("--iterations",type=int,default=1000)
    a=p.parse_args();run(a.out,a.iterations)
