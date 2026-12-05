"""Unified bounded reference runtime. No arbitrary code execution or network scanning."""
import argparse, concurrent.futures as cf, dataclasses, hashlib, json, math, os, pathlib, sqlite3, subprocess, sys, tempfile, uuid, zlib
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes
from engine import power_transform, morton, pixel_address, Engine
from swarm import identify
ROOT=pathlib.Path(__file__).resolve().parent
LIMIT=32*1024*1024; TILE=32768; T=10**18
ABI='JXIR/1'; DOMAIN=10**12

def canon(o): return json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(b): return hashlib.sha256(b).hexdigest()
@dataclasses.dataclass(frozen=True)
class Geometry:
    shape: tuple
    origin: tuple=(0,0,0)
    boundary: str='zero'
    layout: str='x-fastest-u8'
    def validate(self):
        if len(self.shape)!=3 or any(type(x)!=int or not 1<=x<=4*1024*1024 for x in self.shape) or math.prod(self.shape)>4*1024*1024: raise ValueError('shape budget')
        if len(self.origin)!=3 or any(type(x)!=int or not 0<=x<DOMAIN for x in self.origin): raise ValueError('origin')
        if any(a+b>DOMAIN for a,b in zip(self.origin,self.shape)): raise ValueError('geometry outside domain')
        if self.boundary!='zero' or self.layout!='x-fastest-u8': raise ValueError('unsupported geometry profile')
        return self
    def record(self): return dict(shape=list(self.shape),origin=list(self.origin),boundary=self.boundary,layout=self.layout,morton120=str(morton(*self.origin)))

def word(op,dst=0,src=0):return (op<<56)|(dst<<32)|(src<<16)
def program(inverse=False):
    a,b=(5,4) if inverse else (4,5)
    return (word(a,1,0),word(b,2,1),word(11,2,0),word(12,1,0),word(255))

def np_power(raw,g,n,inverse):
    p=1<<(max(g.shape)-1).bit_length(); t=(-n if inverse else n)%p
    a=np.frombuffer(raw,np.uint8).reshape(g.shape[::-1]).copy(); d=1
    while t:
        if t&1:
            for axis in (0,1,2):
                v=np.moveaxis(a,axis,0)
                if d<len(v):v[d:] = v[d:] ^ v[:-d]
        t>>=1;d*=2
    return a.tobytes()

def execute(raw,g,steps=1,inverse=False,backend='native',code=None):
    g.validate()
    if len(raw)!=math.prod(g.shape) or type(steps)!=int or not 0<=steps<=T or type(inverse)!=bool:raise ValueError('typed operand or iteration budget')
    canonical=program(inverse); code=canonical if code is None else tuple(code)
    if code!=canonical:raise ValueError('only validated fixed-program JXIR/1 supported')
    if backend not in ('native','numpy'):raise ValueError('backend')
    regs={0:raw}; verified=False; committed=None; native_dispatch=0; passes=0
    for w in code:
        op=w>>56; dst=(w>>32)&65535; src=(w>>16)&65535
        if op in (4,5):
            if backend=='native':
                regs[dst],s=power_transform(regs[src],g.shape,steps,op==5); native_dispatch+=s['dispatched_instructions'];passes+=s['axis_shift_passes']
            else:regs[dst]=np_power(regs[src],g,steps,op==5)
        elif op==11:
            if regs[dst]!=regs[src]:raise ValueError('CTR inverse mismatch')
            verified=True
        elif op==12:
            if not verified:raise ValueError('CTR not verified')
            committed=regs[dst]
        elif op==255:
            if committed is None:raise ValueError('no commit')
    return committed,dict(abi=ABI,backend=backend,ir_words=[f'{w:016x}' for w in code],ir_dispatch=len(code),native_dispatch=native_dispatch,native_axis_passes=passes,logical_steps=str(steps),verified=verified,geometry=g.record())

# 256 one-hot inputs -> 8 independent linear threshold outputs. Maximum-likelihood
# per-context bit labels on training prefix; exact deterministic inference uses the
# compiled 256-byte lookup table. No floating-point dependence in decoder.
def train_model(raw):
    n=min(len(raw)//4,65536); train=np.frombuffer(raw[:n],np.uint8)
    table=np.arange(256,dtype=np.uint8)
    if n>=2:
        count=np.bincount(train[:-1],minlength=256)
        for bit in range(8):
            ones=np.bincount(train[:-1],weights=(train[1:]>>bit)&1,minlength=256).astype(np.int64)
            learned=(2*ones>count).astype(np.uint8)
            table=(table & np.uint8(255^(1<<bit))) | (np.where(count>0,learned,(np.arange(256)>>bit)&1).astype(np.uint8)<<bit)
    held=np.frombuffer(raw[n:],np.uint8)
    m=dict(architecture='256 one-hot -> 8 linear threshold outputs',training_bytes=n,heldout_transitions=max(0,len(held)-1))
    if len(held)>1:
        m.update(heldout_exact_byte_accuracy=float(np.mean(table[held[:-1]]==held[1:])),previous_byte_baseline=float(np.mean(held[:-1]==held[1:])))
    return table.tobytes(),m

def residual(b,table):
    a=np.frombuffer(b,np.uint8); pred=np.empty_like(a);pred[0]=0;pred[1:]=np.frombuffer(table,np.uint8)[a[:-1]];return (a^pred).tobytes()
def reconstruct(r,table):
    a=bytearray(r);prev=0
    for i in range(len(a)):
        a[i]^=table[prev] if i else 0;prev=a[i]
    return bytes(a)
def inflate(b,n):
    d=zlib.decompressobj();r=d.decompress(b,n+1)
    if len(r)!=n or not d.eof or d.unused_data or d.unconsumed_tail:raise ValueError('invalid compressed payload')
    return r

def pack(raw,table,index):
    n=len(raw);b=raw.ljust(TILE,b'\0');g=Geometry((32,32,32),(index*32,0,0));e,_=execute(b,g);r=residual(b,table);er,_=execute(r,g)
    options=(b,zlib.compress(b,3),zlib.compress(e,3),zlib.compress(er,3),zlib.compress(r,3));mode=min(range(5),key=lambda i:len(options[i])+(256 if i in (3,4) else 0))
    meta=dict(index=index,geometry=g.record(),used=n,mode=mode,sha256=sha(raw));payload=options[mode]
    if unpack(meta,payload,table)!=raw:raise ValueError('candidate mismatch')
    return meta,payload

def unpack(m,p,table):
    mode=m['mode'];n=m['used'];idx=m['index'];g=Geometry((32,32,32),(idx*32,0,0));g.validate()
    if m['geometry']!=g.record() or mode not in range(5) or not 1<=n<=TILE or len(table)!=256:raise ValueError('block metadata')
    b=inflate(p,TILE) if mode else p
    if len(b)!=TILE:raise ValueError('tile length')
    if mode in (2,3):b,_=execute(b,g,inverse=True)
    if mode in (3,4):b=reconstruct(b,table)
    if any(b[n:]) or sha(b[:n])!=m['sha256']:raise ValueError('padding or digest mismatch')
    return b[:n]

AGENTS=('binary','container','vision','media','document','text')
def agents(raw,workers):
    kind=identify(raw)
    with tempfile.TemporaryDirectory(prefix='jx-inspection-') as d:
        p=pathlib.Path(d)/'source';p.write_bytes(raw)
        def run(agent):
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
            # No credentials in worker environment. This is a bounded process, NOT an OS security sandbox.
            env={k:v for k,v in env.items() if k in ('PATH','LANG','LC_ALL','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','SYSTEMROOT')}
            try:
                q=subprocess.run([sys.executable,str(ROOT/'worker.py'),agent,kind,str(p)],env=env,cwd=d,capture_output=True,timeout=45,check=True)
                if len(q.stdout)>4*1024*1024:raise ValueError('report budget')
                result=json.loads(q.stdout);return agent,result
            except Exception as e:return agent,dict(status='error',error=type(e).__name__)
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:return kind,dict(ex.map(run,AGENTS))

def key_for(master,salt):return HKDF(algorithm=hashes.SHA256(),length=32,salt=salt,info=b'JX-unified-v1').derive(master)
def nonce(i):return i.to_bytes(12,'big')
class Store:
    def __init__(self,path,key,workers=4):
        if len(key)!=32 or not 1<=workers<=8:raise ValueError('key/worker budget')
        self.path=str(path);self.key=key;self.workers=workers
        with self.connect() as c:
            c.execute('PRAGMA journal_mode=WAL');c.executescript('CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,salt BLOB NOT NULL,manifest BLOB NOT NULL);CREATE TABLE IF NOT EXISTS blocks(job TEXT NOT NULL REFERENCES jobs(id),idx INTEGER NOT NULL,cipher BLOB NOT NULL,PRIMARY KEY(job,idx));')
    def connect(self):
        c=sqlite3.connect(self.path,timeout=30);c.execute('PRAGMA foreign_keys=ON');c.execute('PRAGMA synchronous=FULL');return c
    def ingest(self,raw,fail=False,crash=False):
        if not 0<len(raw)<=LIMIT:raise ValueError('input budget')
        kind,analysis=agents(raw,self.workers); table,training=train_model(raw); jid=str(uuid.uuid4());salt=os.urandom(32);aes=AESGCM(key_for(self.key,salt));chunks=[raw[i:i+TILE] for i in range(0,len(raw),TILE)]
        with cf.ThreadPoolExecutor(max_workers=self.workers) as ex: packed=list(ex.map(lambda i:pack(chunks[i],table,i),range(len(chunks))))
        rows=[m for m,p in packed]; report=dict(abi=ABI,job=jid,kind=kind,source_bytes=len(raw),source_sha256=sha(raw),agents=analysis,analysis_complete=all(a['status'] in ('ok','not_applicable') for a in analysis.values()),model=training,table=table.hex(),blocks=rows,root=sha(canon(rows)))
        aad=(ABI+':'+jid).encode(); manifest=aes.encrypt(nonce((1<<96)-1),canon(report),aad)
        with self.connect() as c:
            c.execute('BEGIN IMMEDIATE');c.execute('INSERT INTO jobs VALUES(?,?,?)',(jid,salt,manifest))
            for i,(m,p) in enumerate(packed):c.execute('INSERT INTO blocks VALUES(?,?,?)',(jid,i,aes.encrypt(nonce(i),p,aad+canon(m))))
            restored,rr=self._restore(c,jid)
            if restored!=raw or rr!=report:raise ValueError('transaction CTR mismatch')
            if fail:raise RuntimeError('injected precommit failure')
            if crash:os._exit(77)
        return self.summary(report,sum(len(p)+16 for m,p in packed)+len(manifest)+32)
    @staticmethod
    def summary(report,stored=None):
        r={k:v for k,v in report.items() if k not in ('table','blocks')};r.update(blocks=len(report['blocks']),mode_counts={str(m):sum(x['mode']==m for x in report['blocks']) for m in range(5)},exact=True)
        if stored is not None:r['encrypted_payload_bytes']=stored
        return r
    def _restore(self,c,jid):
        jid=str(uuid.UUID(jid));row=c.execute('SELECT salt,manifest FROM jobs WHERE id=?',(jid,)).fetchone()
        if row is None:raise KeyError('unknown job')
        salt,manifest=row;aes=AESGCM(key_for(self.key,salt));aad=(ABI+':'+jid).encode();r=json.loads(aes.decrypt(nonce((1<<96)-1),manifest,aad));table=bytes.fromhex(r['table']);n=r['source_bytes'];rows=r['blocks']
        if r['abi']!=ABI or r['job']!=jid or not 0<n<=LIMIT or len(rows)!=(n+TILE-1)//TILE or sha(canon(rows))!=r['root']:raise ValueError('manifest contract')
        blocks=c.execute('SELECT idx,cipher FROM blocks WHERE job=? ORDER BY idx',(jid,)).fetchall()
        if len(blocks)!=len(rows):raise ValueError('block count')
        out=bytearray()
        for i,((idx,blob),m) in enumerate(zip(blocks,rows)):
            if idx!=i or m['index']!=i or m['used']!=min(TILE,n-i*TILE):raise ValueError('block order')
            out+=unpack(m,aes.decrypt(nonce(i),blob,aad+canon(m)),table)
        if len(out)!=n or sha(out)!=r['source_sha256']:raise ValueError('source digest')
        return bytes(out),r
    def restore(self,jid):
        with self.connect() as c:return self._restore(c,jid)[0]
    def report(self,jid):
        with self.connect() as c:return self.summary(self._restore(c,jid)[1])
    def count(self):
        with self.connect() as c:return c.execute('SELECT count(*) FROM jobs').fetchone()[0]
    def tile(self,jid,tx,ty,steps):
        class Adapter(Engine):
            def __init__(self,store):self.s=store
            def manifest(self,j):
                r=self.s.report(j);return {'job':r['job'],'modality':r['kind']}
            def restore(self,j):return self.s.restore(j)
        return Adapter(self).virtual_tile_power(jid,tx,ty,steps)

def main():
    p=argparse.ArgumentParser();p.add_argument('--db',default='jx.sqlite');sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('ingest');a.add_argument('source');a.add_argument('--workers',type=int,default=4)
    a=sub.add_parser('restore');a.add_argument('job');a.add_argument('output')
    a=sub.add_parser('report');a.add_argument('job')
    a=sub.add_parser('tile');a.add_argument('job');a.add_argument('tx',type=int);a.add_argument('ty',type=int);a.add_argument('steps',type=int);a.add_argument('output')
    args=p.parse_args();s=Store(args.db,bytes.fromhex(os.environ['JX_KEY']),getattr(args,'workers',4))
    if args.cmd=='ingest':
        with open(args.source,'rb') as f:b=f.read(LIMIT+1)
        print(json.dumps(s.ingest(b),indent=2))
    elif args.cmd=='restore':
        with open(args.output,'xb') as f:f.write(s.restore(args.job))
    elif args.cmd=='report':print(json.dumps(s.report(args.job),indent=2))
    else:
        b,r=s.tile(args.job,args.tx,args.ty,args.steps)
        with open(args.output,'xb') as f:f.write(b)
        print(json.dumps(r,indent=2))
if __name__=='__main__':main()
