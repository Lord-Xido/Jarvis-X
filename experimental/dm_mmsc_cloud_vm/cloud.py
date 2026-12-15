#!/usr/bin/env python3
"""Private VM provisioning and bounded-restart supervisor."""
import argparse,json,os,pathlib,secrets,signal,subprocess,sys,time
ROOT=pathlib.Path(__file__).resolve().parent
os.umask(0o077)
def cmd(*a):subprocess.run(a,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
def secret(p,b):
 with p.open('xb') as f:f.write(b)
def init(base,mode,port):
 if not 1024<=port<=65526:raise ValueError('port range')
 if mode=='compose' and os.getuid()==0:raise ValueError('provision as non-root host user')
 base.mkdir(mode=0o700);ca=base/'ca';ca.mkdir();g=base/'gateway';g.mkdir();state=base/'state';state.mkdir()
 cmd('openssl','req','-x509','-newkey','rsa:2048','-nodes','-days','365','-sha256','-subj','/CN=DM staging CA','-addext','basicConstraints=critical,CA:TRUE','-addext','keyUsage=critical,keyCertSign,cRLSign','-keyout',str(ca/'key.pem'),'-out',str(ca/'cert.pem'))
 def leaf(d,name,i):
  cmd('openssl','req','-new','-newkey','rsa:2048','-nodes','-subj','/CN='+name,'-keyout',str(d/'key.pem'),'-out',str(d/'csr'))
  (d/'ext').write_text('basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\nsubjectAltName=DNS:localhost,DNS:'+name+',IP:127.0.0.1\n')
  cmd('openssl','x509','-req','-in',str(d/'csr'),'-CA',str(ca/'cert.pem'),'-CAkey',str(ca/'key.pem'),'-set_serial',str(i),'-days','90','-sha256','-extfile',str(d/'ext'),'-out',str(d/'cert.pem'))
  (d/'csr').unlink();(d/'ext').unlink()
 leaf(g,'gateway',1);secret(g/'state.key',secrets.token_bytes(32));secret(g/'token',secrets.token_bytes(32));secret(g/'ca.pem',(ca/'cert.pem').read_bytes())
 dest=str(g) if mode=='local' else '/config';shards=[];services={}
 common={'image':'dm-mmsc-cloud:staging','user':f'{os.getuid()}:{os.getgid()}','restart':'unless-stopped','read_only':True,'tmpfs':['/tmp:rw,noexec,nosuid,size=128m'],'cap_drop':['ALL'],'security_opt':['no-new-privileges:true'],'pids_limit':96,'mem_limit':'512m','networks':['private']}
 for i in range(8):
  name=f'worker{i}';d=base/name;d.mkdir();leaf(d,name,i+2);t=secrets.token_bytes(32);secret(d/'token',t);secret(g/(name+'.token'),t)
  host='127.0.0.1' if mode=='local' else name;wp=port+i+1 if mode=='local' else 8766
  shards.append({'url':f'https://{host}:{wp}/shard','token_file':dest+'/'+name+'.token','ca_file':dest+'/ca.pem'})
  services[name]={**common,'entrypoint':['python3','/app/shard_worker.py'],'command':['/config/token','8766'],'environment':{'DM_BIND':'0.0.0.0','DM_TLS_CERT':'/config/cert.pem','DM_TLS_KEY':'/config/key.pem'},'volumes':[f'{d}:/config:ro'],'healthcheck':{'test':['CMD','python3','-c','import socket; socket.create_connection(("127.0.0.1",8766),2).close()'],'interval':'10s','timeout':'3s','retries':5}}
 (g/'shards.json').write_text(json.dumps(shards));(g/'tenants.json').write_text(json.dumps([{'dir':str(state) if mode=='local' else '/state','key':dest+'/state.key','token_file':dest+'/token','backend':'remote'}]));(base/'settings.json').write_text(json.dumps({'mode':mode,'port':port}))
 if mode=='compose':
  services['gateway']={**common,'build':{'context':str(ROOT)},'entrypoint':['python3','/app/gateway.py'],'command':['/config/tenants.json','8765'],'environment':{'DM_BIND':'0.0.0.0','DM_TLS_CERT':'/config/cert.pem','DM_TLS_KEY':'/config/key.pem','DM_SHARDS':'/config/shards.json','DM_DISPATCH':'/app/dispatch.py'},'volumes':[f'{g}:/config:ro',f'{state}:/state:rw'],'ports':[f'127.0.0.1:{port}:8765'],'depends_on':{f'worker{i}':{'condition':'service_healthy'} for i in range(8)},'networks':['private','edge'],'mem_limit':'1g'}
  (base/'compose.json').write_text(json.dumps({'services':services,'networks':{'private':{'internal':True},'edge':{}}},indent=2))
def serve(base):
 cfg=json.loads((base/'settings.json').read_text());assert cfg['mode']=='local';port=cfg['port'];stopping=False;ps={};attempts={};next_start={}
 def stop(*_):
  nonlocal stopping;stopping=True
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 def spawn(name):
  d=base/name;env=dict(os.environ,DM_BIND='127.0.0.1',DM_TLS_CERT=str(d/'cert.pem'),DM_TLS_KEY=str(d/'key.pem'))
  if name=='gateway':
   env.update(DM_SHARDS=str(d/'shards.json'),DM_DISPATCH=str(ROOT/'dispatch.py'));argv=[sys.executable,str(ROOT/'gateway.py'),str(d/'tenants.json'),str(port)]
  else:argv=[sys.executable,str(ROOT/'shard_worker.py'),str(d/'token'),str(port+int(name[6:])+1)]
  with (d/'service.log').open('ab') as log:ps[name]=subprocess.Popen(argv,env=env,stdout=log,stderr=log,start_new_session=True)
 names=[f'worker{i}' for i in range(8)]+['gateway']
 try:
  while not stopping:
   for name in names:
    p=ps.get(name)
    if p is None or p.poll() is not None:
     if time.monotonic()<next_start.get(name,0):continue
     attempts[name]=attempts.get(name,0)+1
     if attempts[name]>10:raise RuntimeError('restart budget exhausted: '+name)
     spawn(name);next_start[name]=time.monotonic()+2
   tmp=base/'pids.tmp';tmp.write_text(json.dumps({k:v.pid for k,v in ps.items()}));tmp.replace(base/'pids.json');time.sleep(.2)
 finally:
  for p in ps.values():
   if p.poll() is None:
    try:os.killpg(p.pid,signal.SIGTERM)
    except ProcessLookupError:pass
  for p in ps.values():
   try:p.wait(timeout=3)
   except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['init','serve']);p.add_argument('directory',type=pathlib.Path);p.add_argument('--mode',choices=['local','compose'],default='local');p.add_argument('--port',type=int,default=8765);a=p.parse_args();d=a.directory.resolve()
 if a.action=='init':init(d,a.mode,a.port)
 else:serve(d)
