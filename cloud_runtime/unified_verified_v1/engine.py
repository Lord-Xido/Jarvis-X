import os, json, hashlib, ctypes, zlib, uuid, io, tempfile, subprocess, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from PIL import Image, ImageDraw
import fitz
import numpy as np
ROOT=Path(__file__).resolve().parent
CHUNK=32768; TILE=1024; W=80000; H=45000; LIMIT=32*1024*1024
Image.MAX_IMAGE_PIXELS=20_000_000
PDF_LOCK=threading.RLock()
lib=ctypes.CDLL(str(ROOT/'libjx.so'))
lib.jx_transform.argtypes=[ctypes.c_void_p,*([ctypes.c_size_t]*4),ctypes.c_int]
lib.jx_transform.restype=ctypes.c_int

def canonical(x): return json.dumps(x,sort_keys=True,separators=(',',':')).encode()
def digest(b): return hashlib.sha256(b).hexdigest()
def transform(b,shape,inv=False):
 a=bytearray(b); buf=(ctypes.c_ubyte*len(a)).from_buffer(a)
 if lib.jx_transform(buf,len(a),*shape,int(inv)): raise ValueError('invalid geometry')
 return bytes(a)
def encode(raw,shape):
 candidates=[raw,zlib.compress(raw,3),zlib.compress(transform(raw,shape),3)]
 mode=min(range(3),key=lambda i:len(candidates[i])); return mode,candidates[mode]
def decode(mode,enc,shape):
 n=shape[0]*shape[1]*shape[2]
 if n<1 or n>4*TILE*TILE or mode not in (0,1,2): raise ValueError('invalid metadata')
 if mode:
  d=zlib.decompressobj(); raw=d.decompress(enc,n+1)
  if not d.eof or d.unused_data or d.unconsumed_tail: raise ValueError('invalid compressed stream')
 else: raw=enc
 if len(raw)!=n: raise ValueError('size mismatch')
 return transform(raw,shape,True) if mode==2 else raw

def morton(x,y,z):
 if min(x,y,z)<0 or max(x,y,z)>=10**12: raise ValueError('invalid virtual coordinate')
 return sum(((v>>k)&1)<<(3*k+j) for k in range(40) for j,v in enumerate((x,y,z)))
def pixel_address(x,y,c=0,b=0):
 if not(0<=x<W and 0<=y<H and 0<=c<4 and 0<=b<8): raise ValueError('invalid pixel address')
 return 32*(W*y+x)+8*c+b

def atomic(path,data):
 tmp=path.with_suffix('.tmp'); tmp.write_bytes(data); os.replace(tmp,path)
def seal(key,aad,plain):
 nonce=os.urandom(12); return nonce+AESGCM(key).encrypt(nonce,plain,aad)
def open_seal(key,aad,blob): return AESGCM(key).decrypt(blob[:12],blob[12:],aad)

class Engine:
 def __init__(self,store,key,workers=4):
  self.store=Path(store); self.store.mkdir(parents=True,exist_ok=True); self.key=key; self.workers=max(1,min(8,workers))
  if len(key)!=32: raise ValueError('32 byte key required')
 def manifest(self,j):
  j=str(uuid.UUID(j)); p=self.store/j/'manifest.enc'; return json.loads(open_seal(self.key,('manifest:'+j).encode(),p.read_bytes()))
 def _save(self,j,idx,raw,shape,kind,coord,used):
  mode,enc=encode(raw,shape)
  meta=dict(job=j,index=idx,kind=kind,coordinate=coord,morton=str(morton(*coord)),shape=shape,mode=mode,used=used,sha256=digest(raw))
  # fresh random nonce per object; per-job independent key derived by HKDF below
  blob=seal(self.jobkey(j),canonical(meta),enc)
  recovered=decode(mode,open_seal(self.jobkey(j),canonical(meta),blob),shape)
  if recovered!=raw: raise ValueError('CTR mismatch')
  atomic(self.store/j/f'{idx}.enc',blob)
  return dict(meta=meta,stored_bytes=len(blob),cipher_sha256=digest(blob))
 def jobkey(self,j):
  from cryptography.hazmat.primitives.kdf.hkdf import HKDF
  from cryptography.hazmat.primitives import hashes
  return HKDF(algorithm=hashes.SHA256(),length=32,salt=uuid.UUID(j).bytes,info=b'jx-cloud-v1').derive(self.key)
 def restore_object(self,j,r):
  m=r['meta']; blob=(self.store/j/f"{m['index']}.enc").read_bytes()
  if m['job']!=j or digest(blob)!=r['cipher_sha256']: raise ValueError('object integrity')
  raw=decode(m['mode'],open_seal(self.jobkey(j),canonical(m),blob),m['shape'])
  if digest(raw)!=m['sha256']: raise ValueError('raw integrity')
  return raw[:m['used']]
 def ingest(self,data,name,modality):
  if not 0<len(data)<=LIMIT: raise ValueError('input size limit')
  if modality not in ('pdf','image','audio','video','text','binary'): raise ValueError('unsupported modality')
  j=str(uuid.uuid4()); folder=self.store/j; folder.mkdir(); rows=[]
  try:
   def work(i):
    b=data[i*CHUNK:(i+1)*CHUNK]; return self._save(j,i,b.ljust(CHUNK,b'\0'),(32,32,32),'source',(i,0,0),len(b))
   with ThreadPoolExecutor(max_workers=self.workers) as ex: rows=list(ex.map(work,range((len(data)+CHUNK-1)//CHUNK)))
   preview=self.preview(data,modality)
   if preview is not None:
    a=np.array(preview.convert('RGBA')); h,w=a.shape[:2]
    # RGBA channel fastest, then x, then y
    raw=a.tobytes(); rows.append(self._save(j,len(rows),raw,(4,w,h),'preview',(0,0,1),len(raw)))
    lum=(77*a[:,:,0].astype(np.uint32)+150*a[:,:,1].astype(np.uint32)+29*a[:,:,2].astype(np.uint32)+128)//256
    feat={'width':w,'height':h,'mean_luma':float(lum.mean()),'mean_x_gradient':float(np.abs(np.diff(lum.astype(np.int32),axis=1)).mean()) if w>1 else 0.0}
   else: feat={}
   # commit only after all source blocks and derived preview verified
   m=dict(job=j,name=Path(name).name,modality=modality,source_bytes=len(data),source_sha256=digest(data),objects=rows,features=feat,all_exact=True)
   m['root']=digest(canonical(rows))
   if b''.join(self.restore_object(j,r) for r in rows if r['meta']['kind']=='source')!=data: raise ValueError('job restore mismatch')
   atomic(folder/'manifest.enc',seal(self.key,('manifest:'+j).encode(),canonical(m)))
   return m
  except BaseException:
   import shutil; shutil.rmtree(folder,ignore_errors=True); raise
 def restore(self,j):
  m=self.manifest(j); j=m['job']; out=b''.join(self.restore_object(j,r) for r in m['objects'] if r['meta']['kind']=='source')
  if len(out)!=m['source_bytes'] or digest(out)!=m['source_sha256']: raise ValueError('source mismatch')
  return out
 def preview(self,data,modality):
  if modality=='image':
   with Image.open(io.BytesIO(data)) as im:
    if im.width*im.height>20_000_000: raise ValueError('image too large')
    im.thumbnail((1024,1024)); return im.convert('RGBA')
  if modality=='pdf':
   with PDF_LOCK, fitz.open(stream=data,filetype='pdf') as d:
    p=d[0]; scale=min(1024/p.rect.width,1024/p.rect.height); pix=p.get_pixmap(matrix=fitz.Matrix(scale,scale),alpha=False); return Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
  if modality=='text':
   im=Image.new('RGB',(900,500),'#102338'); draw=ImageDraw.Draw(im); s=data.decode('utf-8','replace')[:2400]; import textwrap
   draw.multiline_text((20,20),'\n'.join(textwrap.wrap(s,110)[:35]),fill='white'); return im
  if modality in ('audio','video'):
   with tempfile.TemporaryDirectory() as t:
    src=Path(t)/'input'; src.write_bytes(data); dst=Path(t)/'preview.png'
    args=['ffmpeg','-nostdin','-v','error','-protocol_whitelist','file,pipe','-threads','1','-filter_threads','1','-filter_complex_threads','1','-i',str(src)]
    args+= ['-t','10','-filter_complex','showwavespic=s=960x300','-frames:v','1'] if modality=='audio' else ['-vf','scale=960:540:force_original_aspect_ratio=decrease','-frames:v','1']
    subprocess.run(args+['-y',str(dst)],check=True,timeout=25,capture_output=True)
    with Image.open(dst) as im: return im.convert('RGBA')
  return None
 def preview_png(self,j):
  m=self.manifest(j); j=m['job']; r=next(r for r in m['objects'] if r['meta']['kind']=='preview'); _,w,h=r['meta']['shape']; im=Image.frombytes('RGBA',(w,h),self.restore_object(j,r)); b=io.BytesIO(); im.save(b,format='PNG'); return b.getvalue()
 def virtual_tile(self,j,tx,ty):
  m=self.manifest(j); j=m['job'];
  if m['modality']!='pdf' or not(0<=tx<79 and 0<=ty<44): raise ValueError('invalid PDF tile')
  x,y=tx*TILE,ty*TILE; w,h=min(TILE,W-x),min(TILE,H-y)
  with PDF_LOCK, fitz.open(stream=self.restore(j),filetype='pdf') as d:
   p=d[0]; sx=W/p.rect.width; sy=H/p.rect.height
   if abs(sx-sy)>1e-6: raise ValueError('80K requires 16:9 PDF page')
   # render clip with guard; crop by absolute pixel origin
   clip=fitz.Rect(max(0,x-2)/sx,max(0,y-2)/sy,min(W,x+w+2)/sx,min(H,y+h+2)/sy)
   pix=p.get_pixmap(matrix=fitz.Matrix(sx,sy),clip=clip,alpha=False)
   im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples).crop((x-pix.x,y-pix.y,x-pix.x+w,y-pix.y+h)).convert('RGBA')
  raw=im.tobytes(); mode,enc=encode(raw,(4,w,h)); restored=decode(mode,enc,(4,w,h))
  if raw!=restored: raise ValueError('tile CTR')
  out=io.BytesIO(); Image.frombytes('RGBA',(w,h),restored).save(out,format='PNG')
  return out.getvalue(),dict(tile=[tx,ty],pixels=w*h,mode=mode,raw_sha256=digest(raw),encoded_bytes=len(enc),exact=True,first_bit=pixel_address(x,y))

# Fixed verified bytecode program, using a 64-bit iteration parameter in the execution context.
lib.jx_power.argtypes=[ctypes.c_void_p,*([ctypes.c_size_t]*4),ctypes.c_uint64,ctypes.c_int,ctypes.POINTER(ctypes.c_uint64)]
lib.jx_power.restype=ctypes.c_int

def power_transform(raw,shape,steps,inverse=False):
 if not isinstance(steps,int) or not 0<=steps<=10**18: raise ValueError('iteration limit')
 a=bytearray(raw); b=(ctypes.c_ubyte*len(a)).from_buffer(a); stats=(ctypes.c_uint64*4)()
 if lib.jx_power(b,len(a),*shape,steps,int(inverse),stats): raise ValueError('VM rejected')
 return bytes(a),dict(dispatched_instructions=stats[0],axis_shift_passes=stats[1],verified_commits=stats[2],period_bound=stats[3],logical_steps=str(steps))

def virtual_tile_power(self,j,tx,ty,steps):
 png,base=self.virtual_tile(j,tx,ty)
 with Image.open(io.BytesIO(png)) as im:
  im=im.convert('RGBA'); w,h=im.size; raw=im.tobytes()
 candidate,fwd=power_transform(raw,(4,w,h),steps)
 back,rev=power_transform(candidate,(4,w,h),steps,True)
 if back!=raw: raise ValueError('CTR power mismatch')
 out=io.BytesIO(); Image.frombytes('RGBA',(w,h),candidate).save(out,format='PNG')
 return out.getvalue(),dict(tile=base['tile'],pixels=w*h,source_sha256=digest(raw),candidate_sha256=digest(candidate),exact_inverse=True,forward=fwd,reverse=rev,coordinate_order='x-fastest iteration index i+1000000*j+1000000000000*k')
Engine.virtual_tile_power=virtual_tile_power
