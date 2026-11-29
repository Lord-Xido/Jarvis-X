#!/usr/bin/env python3
"""Explicitly extract, verify and optionally compile/run trusted PDF-ROM payload."""
import argparse, hashlib, json, pathlib, subprocess, tempfile
import fitz
p=argparse.ArgumentParser(); p.add_argument('pdf'); p.add_argument('output'); p.add_argument('--run',action='store_true'); a=p.parse_args()
out=pathlib.Path(a.output).resolve(); out.mkdir(parents=True,exist_ok=True)
with fitz.open(a.pdf) as d:
    manifest=json.loads(d.embfile_get('manifest.json'))
    for name, expected in manifest['sha256'].items():
        if pathlib.Path(name).name!=name or name in ('.','..'): raise ValueError('unsafe attachment name')
        data=d.embfile_get(name)
        if hashlib.sha256(data).hexdigest()!=expected: raise ValueError('hash mismatch: '+name)
        (out/name).write_bytes(data)
print('PDF-ROM verified:',len(manifest['sha256']),'attachments; hashes are not signatures')
if a.run:
    with tempfile.TemporaryDirectory() as td:
        work=pathlib.Path(td); exe=work/'hyper'; subprocess.run(['g++','-O3','-std=c++17',str(out/'hyper.cpp'),'-o',str(exe)],check=True,timeout=90)
        subprocess.run([str(exe),'--selftest'],check=True,cwd=work,timeout=90)
        subprocess.run([str(exe),'--check',str(out/'hyper_checkpoint.bin')],check=True,cwd=work,timeout=90)
        subprocess.run([str(exe)],check=True,cwd=work,timeout=90)
        for name in ('hyper_trace.csv','hyper_checkpoint.bin','hyper_output.ppm'):
            if (work/name).read_bytes()!=(out/name).read_bytes(): raise ValueError('replay differs: '+name)
        print('REPLAY PASS: trace, checkpoint and output are byte-identical')
