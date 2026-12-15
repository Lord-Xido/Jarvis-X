import os, pathlib, tempfile, subprocess, json, urllib.request, urllib.error, base64, socket, time, sys
ROOT=pathlib.Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as td:
 t=pathlib.Path(td);cfg=[];tokens=[]
 for i in range(2):
  d=t/str(i);d.mkdir(mode=0o700);k=d/'key';token=d/'token';k.write_bytes(os.urandom(32));token.write_bytes(os.urandom(32));k.chmod(0o600);token.chmod(0o600);tokens.append(token.read_bytes().hex());cfg.append({'dir':str(d),'key':str(k),'token_file':str(token)})
 f=t/'tenants.json';f.write_text(json.dumps(cfg))
 with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
 url=f'http://127.0.0.1:{port}';p=subprocess.Popen([sys.executable,str(ROOT/'gateway.py'),str(f),str(port)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 try:
  for _ in range(100):
   try:urllib.request.urlopen(url+'/health',timeout=.2).read();break
   except OSError:time.sleep(.03)
  q={'id':'same','expected':0,'text':'synthetic','rgb_b64':base64.b64encode(bytes(3072)).decode(),'pcm_b64':base64.b64encode(bytes(3200)).decode()}
  def call(token,body=q,status=200):
   req=urllib.request.Request(url+'/run',json.dumps(body).encode(),{'Authorization':'Bearer '+token,'Content-Type':'application/json'})
   try:
    with urllib.request.urlopen(req,timeout=30) as r:assert r.status==status;return json.load(r)
   except urllib.error.HTTPError as e:assert e.code==status,(e.code,status)
  call('bad',status=401);call(tokens[0],dict(q,rgb_b64='bad'),400);a=call(tokens[0]);b=call(tokens[1]);assert a['version']==b['version']=='1' and a['state_sha256']==b['state_sha256'];assert call(tokens[0])['idempotent_replay']=='1';call(tokens[0],dict(q,text='changed'),409);assert call(tokens[0],dict(q,id='new',expected=1))['version']=='2';assert call(tokens[1])['version']=='1'
  print(json.dumps({'tenant_namespaces':2,'auth_rejected':True,'invalid_input_rejected':True,'tenant_isolation':True,'idempotency':True,'conflict':True,'TLS_tested':False},indent=2))
 finally:p.terminate();p.wait()
