#!/usr/bin/env python3
"""Million-PDF ROM: Python 3.10+, PyMuPDF, NumPy. No embedded code is auto-executed.
Commands: verify ROM; get ROM X Y OUT.pdf; put ROM X Y INPUT.pdf NEW_ROM.pdf;
reset ROM X Y NEW_ROM.pdf; info ROM X Y. See attached README.
"""
import argparse, hashlib, json, os, pathlib, struct, tempfile, zlib, time
import fitz
import numpy as np
N=1000; BLOCK=65536; CAP=128*1024*1024; BASE='base_rom.pdf'; MAN='manifest.json'; WEIGHTS='ann_weights.json'
MAGIC=b'JXMP1\0'; P=pathlib.Path

def sha(b): return hashlib.sha256(b).hexdigest()
def canonical(o): return json.dumps(o,sort_keys=True,separators=(',',':')).encode()
def coord(x,y):
    if not (0<=x<N and 0<=y<N): raise ValueError('coordinate out of range')
    return y*N+x

def page(x,y): return (y//100)*10+x//100

def features(b,r):
    a=np.frombuffer(b,dtype=np.uint8); d=np.frombuffer(r,dtype=np.uint8)
    return np.array([np.mean(a==0),np.mean(a[1:]==a[:-1]) if len(a)>1 else 1.,len(np.unique(a))/256.,np.mean(d==0),np.mean(d[1:]==d[:-1]) if len(d)>1 else 1.])
def xor(a,b): return np.bitwise_xor(np.frombuffer(a,dtype=np.uint8),np.frombuffer(b,dtype=np.uint8)).tobytes()
def pred(base,i,n): return base[i:i+n].ljust(n,b'\0')
def candidates(b,r): return [b,zlib.compress(b,6),zlib.compress(r,6)]
def train():
    rng=np.random.default_rng(20261129); X=[]; Y=[]
    for k in range(900):
        a=rng.integers(0,256,2048,dtype=np.uint8); ref=rng.integers(0,256,2048,dtype=np.uint8)
        if k%3==1: a=np.resize(rng.integers(0,256,8,dtype=np.uint8),2048)
        if k%3==2: a=ref.copy(); a[rng.choice(2048,16,replace=False)]^=1
        b=a.tobytes(); r=xor(b,ref.tobytes()); X.append(features(b,r)); Y.append(np.argmin([len(v) for v in candidates(b,r)]))
    X=np.array(X); Y=np.array(Y); train=np.arange(720); test=np.arange(720,900)
    w=rng.normal(0,.3,(5,8)); h=np.zeros(8); v=rng.normal(0,.3,(8,3)); c=np.zeros(3); target=np.eye(3)[Y[train]]
    for _ in range(350):
        a=np.tanh(X[train]@w+h); s=a@v+c; e=np.exp(s-s.max(axis=1,keepdims=True)); p=e/e.sum(axis=1,keepdims=True); g=(p-target)/len(train); q=(g@v.T)*(1-a*a)
        w-=.3*(X[train].T@q); h-=.3*q.sum(0); v-=.3*(a.T@g); c-=.3*g.sum(0)
    acc=float(np.mean(np.argmax(np.tanh(X[test]@w+h)@v+c,axis=1)==Y[test]))
    return {'w':w.tolist(),'h':h.tolist(),'v':v.tolist(),'c':c.tolist(),'heldout_accuracy':acc,'train_examples':720,'test_examples':180,'epochs':350,'seed':20261129}
def policy(b,r,w):
    return int(np.argmax(np.tanh(features(b,r)@np.array(w['w'])+w['h'])@np.array(w['v'])+w['c']))
def inflate(b,n):
    d=zlib.decompressobj(); out=d.decompress(b,n+1)
    if len(out)!=n or not d.eof or d.unused_data or d.unconsumed_tail: raise ValueError('bad compressed block')
    return out

def encode(b,base,w):
    if not 0<len(b)<=CAP: raise ValueError('payload size')
    out=bytearray(MAGIC+struct.pack('<Q',len(b))+bytes.fromhex(sha(b))); stats={'ref':0,'raw':0,'zlib':0,'xor':0,'ann_matches':0,'ann_calls':0}
    for i in range(0,len(b),BLOCK):
        x=b[i:i+BLOCK]; p=pred(base,i,len(x))
        if x==p: tag=0; data=b''
        else:
            r=xor(x,p); hint=policy(x,r,w); order=[hint]+[j for j in range(3) if j!=hint]; cs={j:(x if j==0 else zlib.compress(x if j==1 else r,6)) for j in order}; best=min(cs,key=lambda j:(len(cs[j]),j)); tag=best+1; data=cs[best]; stats['ann_calls']+=1; stats['ann_matches']+=int(hint==best)
        stats[['ref','raw','zlib','xor'][tag]]+=1; out.extend(struct.pack('<BI',tag,len(data))); out.extend(data)
    packet=bytes(out)
    if decode(packet,base)!=b: raise ValueError('encoder round trip failed')
    return packet,stats

def decode(packet,base):
    if len(packet)<46 or packet[:6]!=MAGIC: raise ValueError('packet header')
    total=struct.unpack_from('<Q',packet,6)[0]; expected=packet[14:46].hex(); off=46; out=bytearray()
    if not 0<total<=CAP: raise ValueError('packet length')
    for i in range(0,total,BLOCK):
        n=min(BLOCK,total-i); p=pred(base,i,n)
        if off+5>len(packet): raise ValueError('truncated record')
        tag,k=struct.unpack_from('<BI',packet,off); off+=5
        if k>BLOCK+1024 or off+k>len(packet): raise ValueError('block length')
        d=packet[off:off+k]; off+=k
        if tag==0 and k==0: b=p
        elif tag==1 and k==n: b=d
        elif tag==2: b=inflate(d,n)
        elif tag==3: b=xor(inflate(d,n),p)
        else: raise ValueError('invalid opcode')
        out.extend(b)
    if off!=len(packet) or sha(out)!=expected: raise ValueError('payload integrity')
    return bytes(out)

def attach(d,name,cap=CAP+1024*1024):
    if name not in d.embfile_names() or d.embfile_info(name)['size']>cap: raise ValueError('missing or oversized attachment '+name)
    b=d.embfile_get(name)
    if len(b)>cap: raise ValueError('attachment exceeds limit')
    return b

def pdfcheck(b):
    with fitz.open(stream=b,filetype='pdf') as d:
        if d.needs_pass or not len(d): raise ValueError('unreadable PDF')

def load(d):
    m=json.loads(attach(d,MAN,16*1024*1024)); b=attach(d,BASE); wb=attach(d,WEIGHTS,65536)
    if len(d)!=100 or m['format']!='JX-MILLION-1' or m['geometry']!=[1000,1000] or sha(b)!=m['base_sha256'] or sha(wb)!=m['weights_sha256'] or len(b)!=m['base_bytes']: raise ValueError('manifest/base mismatch')
    return m,b,json.loads(wb)
def resolve(d,m,b,a):
    h=m['overrides'].get(str(a),m['base_sha256'])
    if h==m['base_sha256']: return b
    v=decode(attach(d,'obj_'+h),b)
    if sha(v)!=h: raise ValueError('object identity')
    return v

def verify(path,all_addresses=True):
    start=time.perf_counter()
    with fitz.open(path) as d:
        m,b,w=load(d); pdfcheck(b); names=d.embfile_names(); assert len(names)==len(set(names)); ids=m['overrides']; hashes=set(ids.values()); logical_bytes=N*N*len(b)
        for a,h in ids.items():
            if str(int(a))!=a or not 0<=int(a)<N*N or len(h)!=64 or h==m['base_sha256']: raise ValueError('invalid override')
        for h in hashes:
            v=decode(attach(d,'obj_'+h),b)
            if sha(v)!=h: raise ValueError('object hash mismatch')
            pdfcheck(v); logical_bytes+=sum(1 for x in ids.values() if x==h)*(len(v)-len(b))
        if {x for x in names if x.startswith('obj_')}!={'obj_'+h for h in hashes}: raise ValueError('object inventory')
        counts=[0]*100; chain=hashlib.sha256(); bh=bytes.fromhex(m['base_sha256'])
        if all_addresses:
            for a in range(N*N):
                y,x=divmod(a,N); bank=page(x,y); local=(y%100)*100+x%100
                if coord(x,y)!=a or (bank//10*100+local//100,bank%10*100+local%100)!=(y,x): raise ValueError('address error')
                counts[bank]+=1; h=ids.get(str(a)); chain.update(struct.pack('<I',a)+(bytes.fromhex(h) if h else bh))
            if counts!=[10000]*100: raise ValueError('bank cardinality')
        return {'addresses_verified':sum(counts),'bank_counts':counts,'base_sha256':m['base_sha256'],'unique_pdf_objects':1+len(hashes),'overrides':len(ids),'logical_bytes':logical_bytes,'address_digest':chain.hexdigest(),'seconds':time.perf_counter()-start}

def write_atomic(path,b):
    path=P(path)
    if path.exists(): raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as t:
        q=P(t)/'candidate'; q.write_bytes(b)
        if sha(q.read_bytes())!=sha(b): raise ValueError('write integrity')
        os.link(q,path)

def update(rom,x,y,inp,out):
    a=coord(x,y); out=P(out)
    if out.exists(): raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as t:
        q=P(t)/'candidate.pdf'
        with fitz.open(rom) as d:
            m,b,w=load(d); stats={}; h=m['base_sha256']; new_packet=None
            if inp is not None:
                inp=P(inp)
                if inp.stat().st_size>CAP: raise ValueError('payload too big')
                v=inp.read_bytes(); pdfcheck(v); h=sha(v)
                if h!=m['base_sha256'] and 'obj_'+h not in d.embfile_names():
                    new_packet,stats=encode(v,b,w)
            if h==m['base_sha256']: m['overrides'].pop(str(a),None)
            else: m['overrides'][str(a)]=h
            live={'obj_'+v for v in m['overrides'].values()}
            # Rebuild the attachment tree, avoiding in-place PDF name-tree mutations.
            with fitz.open() as fresh:
                fresh.insert_pdf(d)
                fresh.set_metadata(d.metadata)
                for name in d.embfile_names():
                    if name==MAN or (name.startswith('obj_') and name not in live): continue
                    fresh.embfile_add(name,attach(d,name),filename=name)
                if new_packet is not None: fresh.embfile_add('obj_'+h,new_packet,filename='obj_'+h)
                fresh.embfile_add(MAN,canonical(m),filename=MAN)
                fresh.save(q,garbage=4,deflate=True)
        receipt=verify(q)
        with fitz.open(q) as d:
            m,b,w=load(d)
            if sha(resolve(d,m,b,a))!=h: raise ValueError('update verification')
        os.link(q,out)
    return {'coordinate':[x,y],'sha256':h,'codec_stats':stats,'verification':receipt}

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('cmd',choices=['verify','get','put','reset','info']); p.add_argument('rom'); p.add_argument('args',nargs='*'); z=p.parse_args(); a=z.args
    if z.cmd=='verify' and not a: r=verify(z.rom)
    elif z.cmd in ['get','info'] and len(a)==(3 if z.cmd=='get' else 2):
        x,y=map(int,a[:2]); k=coord(x,y)
        with fitz.open(z.rom) as d:
            m,b,w=load(d); v=resolve(d,m,b,k)
        if z.cmd=='get': write_atomic(a[2],v)
        r={'id':k,'page':page(x,y)+1,'bytes':len(v),'sha256':sha(v)}
    elif z.cmd=='put' and len(a)==4: r=update(z.rom,int(a[0]),int(a[1]),a[2],a[3])
    elif z.cmd=='reset' and len(a)==3: r=update(z.rom,int(a[0]),int(a[1]),None,a[2])
    else: p.error('invalid arguments')
    print(json.dumps(r,indent=2))
if __name__=='__main__': main()
