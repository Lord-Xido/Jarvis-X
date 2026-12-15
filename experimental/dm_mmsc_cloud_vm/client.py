"""Submit one explicit, idempotent epoch to the private gateway and verify its media."""
import argparse,base64,hashlib,json,pathlib,ssl,struct,urllib.request,os,wave
p=argparse.ArgumentParser();p.add_argument('directory',type=pathlib.Path);p.add_argument('id');p.add_argument('expected',type=int);p.add_argument('--text',default='Synthetic 3D cloud VM input');p.add_argument('--rgb',type=pathlib.Path);p.add_argument('--pcm',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--port',type=int);a=p.parse_args()
os.umask(0o077);g=a.directory/'gateway';port=a.port or json.loads((a.directory/'settings.json').read_text())['port'];token=(g/'token').read_bytes().hex();ctx=ssl.create_default_context(cafile=str(g/'ca.pem'))
rgb=a.rgb.read_bytes() if a.rgb else bytes(range(256))*12;pcm=a.pcm.read_bytes() if a.pcm else bytes(3200)
q={'id':a.id,'expected':a.expected,'text':a.text,'rgb_b64':base64.b64encode(rgb).decode(),'pcm_b64':base64.b64encode(pcm).decode()}
req=urllib.request.Request(f'https://127.0.0.1:{port}/run',json.dumps(q).encode(),{'Content-Type':'application/json','Authorization':'Bearer '+token})
with urllib.request.urlopen(req,context=ctx,timeout=100) as r:out=json.load(r)
rgba=base64.b64decode(out.pop('rgba_b64'),validate=True);audio=base64.b64decode(out.pop('pcm_b64'),validate=True)
assert len(rgba)==16384 and len(audio)==3200
assert hashlib.sha256(struct.pack('<IIQ',int(out['x']),int(out['y']),len(rgba))+rgba+struct.pack('<Q',len(audio))+audio).hexdigest()==out['media_sha256']
a.output.mkdir(mode=0o700);(a.output/'tile.rgba').write_bytes(rgba);(a.output/'tile.ppm').write_bytes(b'P6\n64 64\n255\n'+bytes(c for i,c in enumerate(rgba) if i%4!=3))
with wave.open(str(a.output/'audio.wav'),'wb') as f:f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000);f.writeframes(audio)
(a.output/'receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
