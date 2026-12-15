#!/usr/bin/env python3
"""Sparse native 3D torus emulator. Python 3.10+, standard library only."""
import hashlib, json, random, struct, time, argparse
from pathlib import Path
L = 10**12
K = L**3
MASK = (1<<64)-1
A = ((1,1,0),(1,2,1),(1,2,2))
AI = ((2,-2,1),(-1,2,-1),(0,-1,1))
I = ((1,0,0),(0,1,0),(0,0,1))
HEADER = struct.Struct('<4sQ')
RECORD = struct.Struct('<15sQ')

def require(ok, message):
    if not ok: raise ValueError(message)

def mul(a,b,n=L):
    return tuple(tuple(sum(a[i][k]*b[k][j] for k in range(3))%n for j in range(3)) for i in range(3))

def power(a,k,n=L):
    out=I
    while k:
        if k&1: out=mul(out,a,n)
        a=mul(a,a,n); k>>=1
    return out

def point(a,p,n=L):
    return tuple(sum(a[i][j]*p[j] for j in range(3))%n for i in range(3))

def morton(p):
    require(len(p)==3 and all(isinstance(v,int) and 0<=v<L for v in p),'coordinate outside torus')
    return sum(((p[j]>>i)&1)<<(3*i+j) for i in range(40) for j in range(3))

def unmorton(m):
    require(0<=m<1<<120,'invalid Morton width')
    p=tuple(sum(((m>>(3*i+j))&1)<<i for i in range(40)) for j in range(3))
    require(all(v<L for v in p),'Morton coordinate outside torus')
    return p

def mux(state,a,n=L):
    out={point(a,p,n):v for p,v in state.items()}
    require(len(out)==len(state),'collision')
    return out

def pack(state):
    words={}
    for (x,y,z),v in state.items():
        require(0<v<256,'noncanonical voxel')
        p=(x,y,z-z%8); words[p]=words.get(p,0)|(v<<(8*(z%8)))
    return words

def unpack(words):
    out={}
    for (x,y,z),w in words.items():
        for j in range(8):
            v=(w>>(8*j))&255
            if v: out[x,y,z+j]=v
    return out

def rot(w,r):
    r%=64
    return ((w<<r)|(w>>(64-r)))&MASK

def key(p):
    return int.from_bytes(hashlib.sha256(struct.pack('<QQQ',*p)).digest()[:8],'little')

def encode(words):
    return {p:rot(w,sum(p))^key(p) for p,w in words.items()}

def decode(words):
    return {p:rot(w^key(p),-sum(p)) for p,w in words.items()}

def serialize(words):
    rec=[]
    for p,w in words.items():
        require(p[2]%8==0 and 0<=w<=MASK,'invalid word')
        rec.append((morton(p),w))
    return HEADER.pack(b'O3VM',len(rec))+b''.join(RECORD.pack(m.to_bytes(15,'little'),w) for m,w in sorted(rec))

def deserialize(data):
    require(len(data)>=HEADER.size,'truncated header')
    magic,count=HEADER.unpack_from(data)
    require(magic==b'O3VM' and len(data)==HEADER.size+count*RECORD.size,'invalid format/length')
    out={}; last=-1
    for raw,w in RECORD.iter_unpack(data[HEADER.size:]):
        m=int.from_bytes(raw,'little'); p=unmorton(m)
        require(m>last and p[2]%8==0,'duplicate, unsorted or unaligned record')
        out[p]=w; last=m
    return out

def residual(a,b):
    return sum((a.get(p,0)^b.get(p,0)).bit_count() for p in a.keys()|b.keys())

def seal(data): return hashlib.sha256(data).hexdigest()

def compute(state):
    # Productive, nontrivial, reversible byte operation on occupied voxels.
    # Multiplication by 3 modulo 256 preserves nonzero support.
    return {p:(3*v)%256 for p,v in state.items()}

def run(count=4096, faults=256, outdir=Path('.')):
    t=time.perf_counter(); rng=random.Random(20261215)
    f=power(A,K); inv=power(AI,K)
    require(mul(f,inv)==I and mul(inv,f)==I,'inverse failure')
    require(mul(A,AI)==I,'base inverse failure')
    # Exhaustive small torus, independent sequential reference.
    small=8; e=37; ff=power(A,e,small); ii=power(AI,e,small)
    seen=set()
    for x in range(small):
        for y in range(small):
            for z in range(small):
                p=(x,y,z); q=p
                for _ in range(e): q=point(A,q,small)
                require(q==point(ff,p,small) and point(ii,q,small)==p,'small torus failure')
                seen.add(q)
    require(len(seen)==small**3,'small torus collision')
    # Sample the FULL modulus, no reduced projection in this computation.
    for _ in range(10000):
        p=tuple(rng.randrange(L) for _ in range(3))
        require(point(inv,point(f,p))==p and unmorton(morton(p))==p,'coordinate failure')
    # Boundary coordinates plus random data, with contiguous 8-byte groups.
    original={(0,0,0):1,(L-1,L-1,L-1):255,(L-1,0,7):128,(0,L-1,L-8):17}
    while len(original)<count:
        x,y,z=(rng.randrange(L) for _ in range(3)); z-=z%8
        for j in range(min(8,count-len(original))): original[x,y,z+j]=rng.randrange(1,256)
    # Productive computation is performed on multiplexed voxels.
    moved=mux(original,f); processed=compute(moved)
    words=pack(processed); encoded=encode(words); blob=serialize(encoded)
    decoded=decode(deserialize(blob)); restored=mux(unpack(decoded),inv)
    expected={p:(v+v+v)&255 for p,v in original.items()}
    err=residual(expected,restored)
    require(err==0 and expected==restored,'productive verification failed')
    # Restore the input using multiplicative inverse of 3 modulo 256.
    back={p:(171*v)%256 for p,v in restored.items()}
    require(back==original,'inward loop failed')
    digest=seal(serialize(pack(original))); recovered=seal(serialize(pack(back)))
    require(digest==recovered,'hash mismatch')
    # Encoded zeros must survive serialization.
    p=(0,0,0); require(deserialize(serialize({p:0}))=={p:0},'zero loss')
    detected=0
    for _ in range(faults):
        b=bytearray(blob); off=HEADER.size+rng.randrange(len(words))*RECORD.size+15+rng.randrange(8)
        b[off]^=1<<rng.randrange(8)
        bad=mux(unpack(decode(deserialize(b))),inv)
        require(residual(expected,bad)>0,'undetected fault'); detected+=1
    malformed=0
    for b in (blob[:-1],b'BAD!'+blob[4:],blob+b'\0'):
        try: deserialize(b)
        except ValueError: malformed+=1
        else: raise ValueError('malformed data accepted')
    report={'status':'PASS','axis':L,'logical_bytes':str(L**3),'iterations_folded':str(K),'exponent_bits':K.bit_length(),'forward':f,'inverse':inv,'exhaustive_small_grid':len(seen),'full_modulus_random_checks':10000,'active_voxels':len(original),'input_words':len(pack(original)),'multiplexed_words':len(words),'serialized_bytes':len(blob),'productive_residual_bits':err,'inward_residual_bits':residual(original,back),'faults_detected':detected,'malformed_rejected':malformed,'input_sha256':digest,'restored_sha256':recovered,'runtime_seconds':round(time.perf_counter()-t,6)}
    outdir.mkdir(parents=True,exist_ok=True)
    (outdir/'jarvis_omega3_1000gb_report.json').write_text(json.dumps(report,indent=2)+'\n')
    (outdir/'jarvis_omega3_1000gb_state.bin').write_bytes(blob)
    print(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--voxels',type=int,default=4096); ap.add_argument('--faults',type=int,default=256); ap.add_argument('--outdir',type=Path,default=Path('.')); args=ap.parse_args()
    require(args.voxels>=4 and args.faults>=0,'invalid test sizes')
    run(args.voxels,args.faults,args.outdir)
