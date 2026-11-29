#!/usr/bin/env python3
"""PDF-ROM filesystem adapter. Requires PyMuPDF and compiled omega3_pdf_vm.
Usage: python omega3_pdf_fs.py pack VM DIRECTORY OUT.pdf
       python omega3_pdf_fs.py unpack VM IN.pdf NEW_DIRECTORY
       python omega3_pdf_fs.py volume VM IN.pdf OUT.bin
All archive data is untrusted. Never executes embedded code.
"""
import sys, pathlib, tempfile, subprocess, json, hashlib, zipfile, shutil, os, re
import fitz
P=pathlib.Path
CAP=128*1024*1024
ARCH='filesystem.o3'; MAN='fs_manifest.json'
def digest(b): return hashlib.sha256(b).hexdigest()
def filehash(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def call(vm,*args): subprocess.run([str(P(vm).resolve()),*map(str,args)],check=True)
def safe(name):
    parts=name.split('/')
    if not parts or any(p in ('','.','..') or '\\' in p or ':' in p or '\x00' in p for p in parts): raise ValueError('unsafe path')
    return parts
def bundle(root, work, vm):
    root=P(root); work=P(work); files=[]; dirs=[]; total=0
    if not root.is_dir() or root.is_symlink(): raise ValueError('directory required')
    with zipfile.ZipFile(work/'files.zip','w',compression=zipfile.ZIP_STORED) as z:
        for p in sorted(root.rglob('*')):
            if p.is_symlink(): raise ValueError('symlinks unsupported')
            name=p.relative_to(root).as_posix(); safe(name)
            if p.is_dir(): dirs.append(name); continue
            if not p.is_file(): raise ValueError('regular files only')
            total+=p.stat().st_size
            if total>CAP: raise ValueError('capacity exceeded')
            b=p.read_bytes(); info=zipfile.ZipInfo(name,(1980,1,1,0,0,0)); z.writestr(info,b)
            files.append({'path':name,'size':len(b),'sha256':digest(b)})
    call(vm,'encode',work/'files.zip',work/ARCH,work/'filesystem_trace.csv')
    m={'format':'O3PDF002-FS1','archive_sha256':filehash(work/ARCH),'zip_sha256':filehash(work/'files.zip'),'files':files,'directories':dirs}
    (work/MAN).write_text(json.dumps(m,indent=2,sort_keys=True)+'\n')
    return m
def add(doc,p,name): doc.embfile_add(name,P(p).read_bytes(),filename=name,ufilename=name,desc='Omega3 PDF-ROM attachment')
def attachment(doc,name,limit):
    if name not in doc.embfile_names(): raise ValueError('missing attachment '+name)
    info=doc.embfile_info(name)
    if info.get('size',limit+1)>limit: raise ValueError('attachment too large')
    b=doc.embfile_get(name)
    if len(b)>limit: raise ValueError('attachment too large')
    return b
def pack(vm,root,out):
    out=P(out)
    if out.exists(): raise FileExistsError(out)
    if out.resolve().is_relative_to(P(root).resolve()): raise ValueError('output must be outside source directory')
    with tempfile.TemporaryDirectory() as d:
        w=P(d); bundle(root,w,vm)
        doc=fitz.open(); page=doc.new_page(); page.insert_text((60,80),'JARVIS-X Omega3 PDF-ROM filesystem',fontsize=16); page.insert_text((60,110),'Attachments contain a reversible 3D tile archive and manifest.',fontsize=10)
        for name in [ARCH,MAN,'filesystem_trace.csv']: add(doc,w/name,name)
        tmp=out.with_name(out.name+'.part'); doc.save(tmp,garbage=4,deflate=True); doc.close(); os.replace(tmp,out)
def unpack(vm,inp,out):
    out=P(out)
    if out.exists(): raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as d:
        w=P(d); stage=w/'restored'; stage.mkdir()
        with fitz.open(inp) as doc:
            m=json.loads(attachment(doc,MAN,16*1024*1024)); a=attachment(doc,ARCH,CAP+32768*13+52)
        if m['format']!='O3PDF002-FS1' or digest(a)!=m['archive_sha256']: raise ValueError('archive manifest mismatch')
        (w/ARCH).write_bytes(a); call(vm,'decode',w/ARCH,w/'files.zip')
        if filehash(w/'files.zip')!=m['zip_sha256']: raise ValueError('ZIP hash mismatch')
        expected={e['path']:e for e in m['files']}
        if len(expected)!=len(m['files']): raise ValueError('duplicate manifest path')
        for name in m['directories']: stage.joinpath(*safe(name)).mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(w/'files.zip') as z:
            infos=z.infolist()
            if len(infos)!=len(expected) or {i.filename for i in infos}!=set(expected): raise ValueError('file inventory')
            if sum(i.file_size for i in infos)>CAP: raise ValueError('size limit')
            for info in infos:
                if info.compress_type!=zipfile.ZIP_STORED: raise ValueError('unexpected compression')
                e=expected[info.filename]; p=stage.joinpath(*safe(info.filename)); b=z.read(info)
                if len(b)!=e['size'] or digest(b)!=e['sha256']: raise ValueError('file mismatch')
                p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(b)
        if out.exists(): raise FileExistsError(out)
        stage.rename(out)
def volume(vm,inp,out):
    with tempfile.TemporaryDirectory() as d:
        w=P(d); a=w/'full.o3'
        with fitz.open(inp) as doc: a.write_bytes(attachment(doc,'full.o3',CAP+32768*13+52))
        call(vm,'decode',a,out)
if __name__=='__main__':
    if len(sys.argv)!=5 or sys.argv[1] not in ('pack','unpack','volume'): raise SystemExit(__doc__)
    {'pack':pack,'unpack':unpack,'volume':volume}[sys.argv[1]](*sys.argv[2:])
