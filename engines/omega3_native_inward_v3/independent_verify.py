import csv,hashlib,struct,json,io
from pathlib import Path
from PIL import Image
import trimesh
rows=list(csv.DictReader(open('inward_trace.csv')))
base={int(r['pc']):r['sha256'] for r in rows if r['phase'] in ('initial','forward')}
assert len(base)==241
for phase in ('reverse','replay'):
 r=[x for x in rows if x['phase']==phase]
 assert len(r)==240 and all(x['sha256']==base[int(x['pc'])] for x in r)
w=Path('final_state.jxa').read_bytes(); assert hashlib.sha256(w).hexdigest()==base[240]; assert w[:5]==b'JXA3\x01'
i=5
def u64():
 global i
 v=struct.unpack_from('<Q',w,i)[0]; i+=8; return v
def blob():
 global i
 n=u64(); b=w[i:i+n]; i+=n; assert len(b)==n; return b
core=blob(); assert core[:5]==b'JX3D\x01' and struct.unpack_from('<Q',core,5)[0]==240 and core[13]==1
i+=48; assert w[i:i+3]==b'\x00\x00\x01'; i+=3
assert u64()==9; n=u64(); assert n==45
parts=[]
for _ in range(n):
 mat=w[i];i+=1; parts.append((mat,*[blob() for _ in range(4)]))
payload=[]
for _ in range(4):
 assert w[i]==1;i+=1;payload.append(blob())
assert i==len(w)
pixels,texture,model,preview=payload
assert texture==Path('alloy_8192.png').read_bytes() and model==Path('fighter_native.glb').read_bytes() and preview==Path('preview.png').read_bytes()
im=Image.open(io.BytesIO(texture)); assert im.size==(8192,8192) and im.tobytes()==pixels
jslen=struct.unpack_from('<I',model,12)[0]; j=json.loads(model[20:20+jslen]); start=28+jslen
for part,mesh in zip(parts,j['meshes']):
 p=mesh['primitives'][0]; assert part[0]==p['material']
 for raw,ai in zip(part[1:],[p['attributes'][k] for k in ('POSITION','NORMAL','TEXCOORD_0')]+[p['indices']]):
  a=j['accessors'][ai];v=j['bufferViews'][a['bufferView']]; off=start+v['byteOffset']; assert model[off:off+v['byteLength']]==raw
scene=trimesh.load('fighter_native.glb',force='scene'); assert sum(len(m.faces) for m in scene.geometry.values())==178560
print('Independent trace: 480 reverse/replay hashes matched; final SHA256 matched.')
print('Independent full-state parse: 45 mesh parts, 180 mesh arrays matched GLB.')
print('Independent 8K PNG decode: 67,108,864 exact grayscale texels.')
print('Independent trimesh loader: 178,560 triangles.')
