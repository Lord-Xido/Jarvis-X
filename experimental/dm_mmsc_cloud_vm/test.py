import pathlib, subprocess, tempfile, os, hashlib, struct, json, concurrent.futures, sqlite3
ROOT=pathlib.Path(__file__).resolve().parent
EXE=ROOT/'production'
def call(*args,ok=True,code=None):
 p=subprocess.run([str(EXE),*map(str,args)],capture_output=True,text=True,timeout=90)
 if ok: assert p.returncode==0,p.stderr;return dict(s.split('=',1) for s in p.stdout.strip().splitlines())
 assert p.returncode!=0,(args,p.stdout)
 if code is not None:assert p.returncode==code,p.returncode
 return p.stderr.strip()
def setup(base):
 base.mkdir(mode=0o700);key=base/'key';key.write_bytes(os.urandom(32));key.chmod(0o600);return key
with tempfile.TemporaryDirectory() as td:
 t=pathlib.Path(td);a=t/'a';b=t/'b';ka=setup(a);kb=setup(b)
 def inputdir(n):
  d=t/n;d.mkdir();(d/'text').write_bytes(b'synthetic test');(d/'rgb').write_bytes(bytes(range(256))*12);(d/'pcm').write_bytes(bytes(range(256))*12);return d
 d=inputdir('input');e=inputdir('input2');(e/'text').write_bytes(b'changed input')
 def run(store,key,id,v,workers=4,inp=d,mode=None):return call('run',store,key,id,v,inp,workers,'cpu',*([mode] if mode else []),ok=mode is None,code=77 if mode=='crash' else None)
 results=[]
 for i in range(8):
  x=run(a,ka,f'job{i}',i);y=run(b,kb,f'job{i}',i,1);assert x['state_sha256']==y['state_sha256'];results.append(x)
  pixels=(d/'rgba.out').read_bytes();pcm=(d/'pcm.out').read_bytes();buf=struct.pack('<IIQ',int(x['x']),int(x['y']),len(pixels))+pixels+struct.pack('<Q',len(pcm))+pcm;assert hashlib.sha256(buf).hexdigest()==x['media_sha256']
 retry=run(a,ka,'job0',0);assert retry['idempotent_replay']=='1' and retry['version']=='1'
 assert 'idempotency conflict' in call('run',a,ka,'job0',0,e,1,'cpu',ok=False)
 assert 'version conflict' in call('run',a,ka,'stale',0,d,1,'cpu',ok=False)
 assert 'candidate codec' in run(a,ka,'fault',8,mode='fault');run(a,ka,'crash',8,mode='crash');assert call('audit',a,ka)['version']=='8'
 with concurrent.futures.ThreadPoolExecutor(2) as pool:
  f=[pool.submit(run,a,ka,'race',8,w,inp) for w,inp in [(1,d),(4,inputdir('input3'))]];r=[v.result() for v in f]
 assert sorted(x['idempotent_replay'] for x in r)==['0','1'];assert call('audit',a,ka)['version']=='9'
 assert 'record authentication' in call('audit',a,kb,ok=False)
 with sqlite3.connect(a/'journal.sqlite') as db:
  data=db.execute('select record from journal where version=5').fetchone()[0];bad=bytearray(data);bad[100]^=1;db.execute('update journal set record=? where version=5',(bad,))
 assert 'record authentication' in call('audit',a,ka,ok=False)
 print(json.dumps({'integrated_sparse_epochs':8,'serial_parallel_exact':True,'independent_media_digests':8,'last_state':results[-1],'historical_retry':True,'id_conflict':True,'stale_version':True,'fault_rollback':True,'process_crash_rollback':True,'concurrent_retry_single_commit':True,'wrong_key_rejected':True,'journal_tamper_rejected':True,'cuda':'not tested'},indent=2))
