#!/usr/bin/env python3
"""Reproducible bounded binary benchmark; diagnostic only, no speedup claim."""
import hashlib, json, os, pathlib, random, subprocess, time
root=pathlib.Path("build/universal_benchmark");root.mkdir(parents=True,exist_ok=True)
exe=pathlib.Path("build/jx3d_media").resolve()
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()
def timed(cmd):
    t=time.perf_counter()
    subprocess.run(cmd,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    return time.perf_counter()-t
results=[]
for size_mib,kind in ((16,"uniform"),(16,"random"),(64,"uniform"),(64,"random")):
    source=root/(f"{kind}-{size_mib}mib.bin")
    size=size_mib*(1<<20)
    with open(source,"wb") as f:
        if kind=="uniform":f.write(b"A"*size)
        else:
            rng=random.Random(20261229)
            for _ in range(size_mib):f.write(rng.randbytes(1<<20))
    encoded=root/(f"{kind}-{size_mib}mib.jxtb")
    restored=root/(f"{kind}-{size_mib}mib.restored")
    copied=root/(f"{kind}-{size_mib}mib.copy")
    copy_seconds=timed(["cp",str(source),str(copied)])
    encode_seconds=timed([str(exe),"encode",str(source),str(encoded)])
    verify_seconds=timed([str(exe),"verify",str(encoded),str(source)])
    decode_seconds=timed([str(exe),"decode",str(encoded),str(restored)])
    assert sha(source)==sha(restored)==sha(copied)
    results.append(dict(kind=kind,size_mib=size_mib,bytes=size,encoded_bytes=encoded.stat().st_size,copy_s=copy_seconds,encode_s=encode_seconds,verify_s=verify_seconds,decode_s=decode_seconds,sha256=sha(source)))
print(json.dumps({"note":"16/64 MiB bounded single-run CI diagnostics; no speedup or large-scale claims","results":results},indent=2))
