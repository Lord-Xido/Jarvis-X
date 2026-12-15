import base64,hashlib,json,os,pathlib,signal,socket,ssl,struct,subprocess,sys,tempfile,time,urllib.request,urllib.error
ROOT=pathlib.Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as td:
 b=pathlib.Path(td)/'private';port=0
 for candidate in range(24000,35000,11):
  ss=[]
  try:
   for n in range(9):
    s=socket.socket();ss.append(s);s.bind(('127.0.0.1',candidate+n))
   port=candidate;break
  except OSError:pass
  finally:
   for s in ss:s.close()
 assert port
 subprocess.run([sys.executable,str(ROOT/'cloud.py'),'init',str(b),'--port',str(port)],check=True)
 token=(b/'gateway/token').read_bytes().hex();ctx=ssl.create_default_context(cafile=str(b/'gateway/ca.pem'));url=f'https://127.0.0.1:{port}'
 p=subprocess.Popen([sys.executable,str(ROOT/'cloud.py'),'serve',str(b)])
 def wait(f):
  for _ in range(200):
   try:
    if f():return
   except (OSError,ValueError,KeyError):pass
   time.sleep(.1)
  raise RuntimeError('readiness timeout')
 def health():
  with urllib.request.urlopen(url+'/health',context=ctx,timeout=1) as r:return r.status==200
 def ids():return json.loads((b/'pids.json').read_text())
 def q(i):return {'id':f'job{i}','expected':i,'text':'synthetic TLS spatial computation','rgb_b64':base64.b64encode(bytes(range(256))*12).decode(),'pcm_b64':base64.b64encode(bytes(3200)).decode()}
 def run(i,status=200,tok=token):
  req=urllib.request.Request(url+'/run',json.dumps(q(i)).encode(),{'Content-Type':'application/json','Authorization':'Bearer '+tok})
  try:
   with urllib.request.urlopen(req,context=ctx,timeout=100) as r:assert r.status==status;return json.load(r)
  except urllib.error.HTTPError as e:assert e.code==status,(e.code,e.read());return None
 try:
  wait(health)
  for n in range(1,9):
   def ready(n=n):
    with socket.create_connection(('127.0.0.1',port+n),1) as s:
     with ctx.wrap_socket(s,server_hostname='127.0.0.1'):return True
   wait(ready)
  try:urllib.request.urlopen(url+'/health',timeout=2);raise AssertionError('untrusted certificate accepted')
  except urllib.error.URLError as e:assert isinstance(e.reason,ssl.SSLCertVerificationError)
  run(0,401,'bad');results=[]
  cpu=b/'cpu';cpu.mkdir(mode=0o700);inp=b/'input';inp.mkdir();(inp/'text').write_text(q(0)['text']);(inp/'rgb').write_bytes(base64.b64decode(q(0)['rgb_b64']));(inp/'pcm').write_bytes(base64.b64decode(q(0)['pcm_b64']))
  for i in range(3):
   a=run(i);raw=subprocess.check_output([str(ROOT/'production'),'run',str(cpu),str(b/'gateway/state.key'),f'job{i}',str(i),str(inp),'1','cpu'],text=True);ref=dict(x.split('=',1) for x in raw.splitlines());assert a['state_sha256']==ref['state_sha256'];rgba=base64.b64decode(a['rgba_b64']);pcm=base64.b64decode(a['pcm_b64']);assert hashlib.sha256(struct.pack('<IIQ',int(a['x']),int(a['y']),len(rgba))+rgba+struct.pack('<Q',len(pcm))+pcm).hexdigest()==a['media_sha256'];results.append({k:a[k] for k in ('version','state_sha256','deviations','media_sha256')})
  old=ids();os.kill(p.pid,signal.SIGSTOP)
  try:
   os.kill(old['worker0'],signal.SIGKILL);run(3,503)
   audit=subprocess.check_output([str(ROOT/'production'),'audit',str(b/'state'),str(b/'gateway/state.key')],text=True);assert 'version=3\n' in audit
  finally:os.kill(p.pid,signal.SIGCONT)
  wait(lambda:ids()['worker0']!=old['worker0']);wait(lambda:ready(1));a=run(3);assert a['version']=='4'
  old=ids();os.kill(old['gateway'],signal.SIGKILL);wait(lambda:ids()['gateway']!=old['gateway']);wait(health);assert run(3)['idempotent_replay']=='1';assert run(4)['version']=='5'
  print(json.dumps({'tls_workers':8,'physical_hosts':1,'tls_certificate_validation':True,'untrusted_ca_rejected':True,'bad_token_rejected':True,'cpu_reference_exact_epochs':3,'independent_media_digests':3,'worker_failure_rollback':True,'worker_auto_restart':True,'gateway_auto_restart':True,'idempotent_recovery':True,'final_version':5,'verified_initial_epochs':results,'docker_executed':False},indent=2))
 finally:p.terminate();p.wait(timeout=20)
