import pathlib,tempfile,subprocess,os,json,time,socket,sys
ROOT=pathlib.Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as td:
 t=pathlib.Path(td);token=t/'token';token.write_bytes(os.urandom(32));token.chmod(0o600);key=t/'key';key.write_bytes(os.urandom(32));key.chmod(0o600);a=t/'a';b=t/'b';a.mkdir(mode=0o700);b.mkdir(mode=0o700);d=t/'input';d.mkdir();(d/'text').write_bytes(b'network benchmark');(d/'rgb').write_bytes(bytes(3072));(d/'pcm').write_bytes(bytes(3200))
 procs=[];cfg=[]
 try:
  for i in range(8):
   with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
   procs.append(subprocess.Popen([sys.executable,str(ROOT/'shard_worker.py'),str(token),str(port)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL));cfg.append({'url':f'http://127.0.0.1:{port}/shard','token_file':str(token)})
  for endpoint in cfg:
   port=int(endpoint['url'].split(':')[2].split('/')[0]);ready=False
   for _ in range(100):
    try:
     with socket.create_connection(('127.0.0.1',port),.1):ready=True;break
    except OSError:time.sleep(.03)
   assert ready
  f=t/'config.json';f.write_text(json.dumps(cfg));env=dict(os.environ,DM_SHARDS=str(f),DM_DISPATCH=str(ROOT/'dispatch.py'))
  def run(store,id,v,backend,ok=True):
   p=subprocess.run([str(ROOT/'production'),'run',str(store),str(key),id,str(v),str(d),'4',backend],env=env,capture_output=True,text=True,timeout=60);assert (p.returncode==0)==ok,p.stderr
   return dict(s.split('=',1) for s in p.stdout.strip().splitlines()) if ok else p.stderr
  for i in range(3):
   x=run(a,f'job{i}',i,'remote');y=run(b,f'job{i}',i,'cpu');assert x['state_sha256']==y['state_sha256']
  procs[0].terminate();procs[0].wait();assert 'remote backend failed' in run(a,'failed',3,'remote',False)
  audit=subprocess.check_output([str(ROOT/'production'),'audit',str(a),str(key)],text=True);assert 'version=3\n' in audit
  print(json.dumps({'loopback_worker_processes':8,'remote_epochs':3,'cpu_reference_exact':True,'worker_failure_rollback':True,'last_digest':x['state_sha256'],'physical_hosts':1,'TLS_tested':False},indent=2))
 finally:
  for p in procs:
   if p.poll() is None:p.terminate();p.wait()
