"""Extract and validate an explicitly chosen cartridge. Never execute attachments."""
import hashlib,json,pathlib,sys
from pypdf import PdfReader
if len(sys.argv)!=3: raise SystemExit('usage: python extract.py cartridge.pdf newdir')
pdf=pathlib.Path(sys.argv[1]); assert pdf.stat().st_size<=32*1024*1024
r=PdfReader(pdf); assert len(r.pages)==1000
allowed={'omega1000.cpp','omega_vm.cpp','final.jxb','final.asm','vm_tuning.csv','vm_receipt.txt','final8k.png','README.md','extract.py','instruction_trace.csv','replay_receipt.txt','manifest.json'}
if set(r.attachments)!=allowed: raise ValueError('unexpected attachments')
blobs={}
for name in allowed:
    items=r.attachments[name]
    if len(items)!=1 or len(items[0])>16*1024*1024: raise ValueError('attachment count or size')
    blobs[name]=items[0]
m=json.loads(blobs['manifest.json']); assert m['format']=='JX-OMEGA1000-VM-v1' and set(m['sha256'])==allowed-{'manifest.json'}
for name,digest in m['sha256'].items():
    if hashlib.sha256(blobs[name]).hexdigest()!=digest: raise ValueError('digest mismatch: '+name)
p=pathlib.Path(sys.argv[2]);p.mkdir(exist_ok=False)
for name,data in blobs.items(): (p/name).write_bytes(data)
print('PASS: 12 attachments verified and extracted; inspect source before execution')
