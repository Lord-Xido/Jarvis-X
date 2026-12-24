import hashlib,struct,pathlib
root=pathlib.Path(__file__).resolve().parent
b=(root/'million.state').read_bytes(); p=(root/'million.bin').read_bytes()
assert b[:8]==b'JXST0001' and p[:8]==b'JXIN0001'
assert len(p)==96
ops=struct.unpack_from('<11Q',p,8)
assert [x>>56 for x in ops]==[1,2,3,4,5,6,7,8,9,10,255]
assert ops[0]&((1<<56)-1)==1_000_000 and all((x&((1<<56)-1))==0 for x in ops[1:])
cursor=int.from_bytes(b[8:20],'little'); assert cursor<2**90
epoch,accepted,rotation,hold,majority,repair,tiles=struct.unpack_from('<QQIQQQQ',b,20)
assert epoch==1_000_000 and accepted==majority+repair and hold+accepted==epoch and 1<=rotation<=89
assert tiles==64 and len(b)==72+44*tiles
mask=(1<<64)-1
base=1<<27

def mix(x):
    x=(x+0x9e3779b97f4a7c15)&mask
    x=((x^(x>>30))*0xbf58476d1ce4e5b9)&mask
    x=((x^(x>>27))*0x94d049bb133111eb)&mask
    return x^(x>>31)

def morton(x,y,z):
    return sum(((v>>i)&1)<<(3*i+j) for j,v in enumerate((x,y,z)) for i in range(30))
expected={morton(base+x,base+y,base+z) for x in range(4) for y in range(4) for z in range(4)}
seen=set(); loss=0
for i in range(tiles):
    off=72+i*44; k=int.from_bytes(b[off:off+12],'little'); assert k in expected and k not in seen; seen.add(k)
    for j,w in enumerate(struct.unpack_from('<4Q',b,off+12)):
        target=mix((k&mask)^(k>>64)^mix(j+19)); loss+=(w^target).bit_count()
assert seen==expected and loss==0
print('Independent Python verification: bytecode, counters, 64 tile addresses, 256 target words, final Hamming loss=0 PASS')
for name,data in [('million.state',b),('million.bin',p)]: print(name,hashlib.sha256(data).hexdigest())
