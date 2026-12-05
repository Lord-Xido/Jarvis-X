import os,tempfile,io,wave,subprocess,hashlib,json,time
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient
import numpy as np

def run():
 with tempfile.TemporaryDirectory() as td:
  os.environ.update(JX_KEY=os.urandom(32).hex(),JX_TOKEN='test-only-'+os.urandom(16).hex(),JX_STORE=td+'/store')
  from app import app,engine
  from engine import transform,pixel_address
  start=time.monotonic(); cases=[]; tiles=[]; rng=np.random.default_rng(73)
  for shape in [(32,32,32),(4,19,23),(4,128,968)]:
   raw=rng.integers(0,256,np.prod(shape),dtype=np.uint8).tobytes(); assert transform(transform(raw,shape),shape,True)==raw
  c=TestClient(app); h={'Authorization':'Bearer '+os.environ['JX_TOKEN']}; assert c.get('/').status_code==200; assert c.get('/health').status_code==200; assert c.post('/jobs?modality=text',content=b'no').status_code==401
  im=Image.new('RGB',(160,96),'navy'); b=io.BytesIO(); im.save(b,format='PNG'); png=b.getvalue()
  b=io.BytesIO(); t=np.arange(8000); signal=(np.sin(2*np.pi*440*t/8000)*16000).astype('<i2');
  with wave.open(b,'wb') as f: f.setnchannels(1); f.setsampwidth(2); f.setframerate(8000); f.writeframes(signal.tobytes())
  video=Path(td)/'video.mp4'; subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','testsrc2=size=160x96:rate=10','-t','1','-c:v','mpeg4','-threads','1','-y',str(video)],check=True)
  sources={'pdf':Path('JARVIS-X_80K_virtual_frame.pdf').read_bytes(),'image':png,'audio':b.getvalue(),'video':video.read_bytes(),'text':b'JARVIS-X verified visual ROM\n'*3000,'binary':rng.integers(0,256,100003,dtype=np.uint8).tobytes()}
  ids={}
  for kind,raw in sources.items():
   r=c.post('/jobs',params={'modality':kind,'name':kind+'.bin'},headers=h,content=raw); assert r.status_code==200,(kind,r.text[:300]); m=r.json(); j=m['job']; ids[kind]=j; assert c.get(f'/jobs/{j}',headers=h).json()==m
   r=c.get(f'/jobs/{j}/restore',headers=h); assert r.status_code==200 and r.content==raw
   if kind!='binary':
    r=c.get(f'/jobs/{j}/preview',headers=h); assert r.status_code==200,(kind,r.text[:300]); Image.open(io.BytesIO(r.content)).verify()
   cases.append({'modality':kind,'bytes':len(raw),'objects':len(m['objects']),'encrypted_payload_bytes':sum(x['stored_bytes'] for x in m['objects']),'exact':True,'preview':kind!='binary'})
  j=ids['pdf']
  for x,y in [(0,0),(39,21),(78,43)]:
   r=c.get(f'/jobs/{j}/tile/{x}/{y}',headers=h); assert r.status_code==200,r.text[:300]; receipt=json.loads(r.headers['X-JX-Receipt']); assert receipt['exact']; Image.open(io.BytesIO(r.content)).verify(); tiles.append(receipt)
  power_receipts=[]
  for steps in (10**18-1,10**18):
   r=c.get(f'/jobs/{j}/tile/39/21/power',params={'steps':steps},headers=h); assert r.status_code==200,r.text[:300]; pr=json.loads(r.headers['X-JX-Receipt']); assert pr['exact_inverse']; assert (pr['source_sha256']==pr['candidate_sha256'])==(steps==10**18); Image.open(io.BytesIO(r.content)).verify(); power_receipts.append(pr)
  assert c.get(f'/jobs/{j}/tile/39/21/power',params={'steps':10**18+1},headers=h).status_code==400
  assert c.get(f'/jobs/{j}/tile/39/21/power').status_code==401
  assert c.get('/address?x=79999&y=44999&c=3&b=7',headers=h).json()['bit_address']==115199999999
  assert c.get('/address?x=80000&y=0',headers=h).status_code==400
  # persistence / fresh engine instance with same key
  from engine import Engine
  e=Engine(engine.store,engine.key); assert e.restore(ids['pdf'])==sources['pdf']
  p=engine.store/ids['binary']/'0.enc'; a=bytearray(p.read_bytes()); a[-1]^=1;p.write_bytes(a); assert c.get(f"/jobs/{ids['binary']}/restore",headers=h).status_code==400
  from engine import seal,open_seal
  from cryptography.exceptions import InvalidTag
  blob=bytearray(seal(engine.key,b'coords',b'payload'));blob[-1]^=1
  try: open_seal(engine.key,b'coords',blob); raise AssertionError('tamper accepted')
  except InvalidTag: pass
  q=subprocess.check_output(['./vision_quine']); assert q==Path('vision_quine.cpp').read_bytes(); st=subprocess.check_output(['./vision_quine','selftest'],text=True).strip()
  result={'all_pass':True,'modalities':cases,'source_bytes_verified':sum(x['bytes'] for x in cases),'virtual_tiles':tiles,'power_endpoint_receipts':power_receipts,'pixels_verified':sum(x['pixels'] for x in tiles),'native_codec_shapes_tested':3,'unauthorized_rejected':True,'tamper_rejected':True,'gcm_tag_rejected':True,'persistence_reopen':True,'quine_exact':True,'quine_sha256':hashlib.sha256(q).hexdigest(),'quine_selftest':st,'elapsed_seconds':round(time.monotonic()-start,3),'environment':'local FastAPI TestClient, compiled C++17, local encrypted disk; not cloud deployment'}
  Path('verification.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__':run()
