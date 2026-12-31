#!/usr/bin/env python3
"""Independent reference oracle for the JARVIS-X million-instruction VM."""
import argparse
import hashlib
import pathlib
import re
import subprocess
import sys
MASK=(1<<64)-1
PAT=re.compile(rb'^\s*0x([0-9a-fA-F]{8})u, // instruction (\d{7})$', re.M)
def oracle(source):
    data=source.read_bytes()
    state=0x123456789abcdef0
    count=0
    for m in PAT.finditer(data):
        word=int(m.group(1),16)
        index=int(m.group(2))
        assert index==count, f'instruction gap at {count}'
        op=word>>30
        arg=word&0x3fffffff
        if op==0: state=(state+arg)&MASK
        elif op==1: state^=arg
        elif op==2:
            n=arg&63
            if n: state=((state<<n)|(state>>(64-n)))&MASK
        else: state=(state-arg)&MASK
        count+=1
    assert count==1000000, f'expected 1000000, got {count}'
    return state,hashlib.sha256(data).hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('source',type=pathlib.Path)
    p.add_argument('executable',type=pathlib.Path)
    args=p.parse_args()
    state,digest=oracle(args.source)
    output=subprocess.check_output([str(args.executable.resolve())],text=True,timeout=120)
    assert f'VM PASS instructions=1000000 state={state}' in output, output
    print(f'INWARD ORACLE PASS instructions=1000000 state={state} sha256={digest}')
if __name__=='__main__':
    try: main()
    except Exception as exc:
        print(f'INWARD ORACLE FAIL: {exc}',file=sys.stderr)
        sys.exit(1)
