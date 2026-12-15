"""Single-host staging gateway. Pre-provisioned isolated tenant directories; no arbitrary code."""
import base64, hmac, json, os, pathlib, subprocess, tempfile, threading, sys, ssl, signal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ROOT=pathlib.Path(__file__).resolve().parent
cfg=json.loads(pathlib.Path(sys.argv[1]).read_text());PORT=int(sys.argv[2]);HOST=os.environ.get('DM_BIND','127.0.0.1')
TENANTS=[];seen=set();tokens=set();keys=set()
for t in cfg:
 d=pathlib.Path(t['dir']).resolve();k=pathlib.Path(t['key']).resolve();token=pathlib.Path(t['token_file']).read_bytes().hex();key_bytes=k.read_bytes()
 if len(token)!=64 or len(key_bytes)!=32 or d in seen or token in tokens or key_bytes in keys:raise ValueError('tenant isolation configuration')
 seen.add(d);tokens.add(token);keys.add(key_bytes);TENANTS.append((token,d,k,t.get('backend','cpu')))
SLOTS=threading.BoundedSemaphore(2)
class Handler(BaseHTTPRequestHandler):
 def setup(self):super().setup();self.connection.settimeout(5)
 def respond(self,status,data):
  b=json.dumps(data,separators=(',',':')).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(b)));self.send_header('Connection','close');self.end_headers();self.wfile.write(b);self.close_connection=True
 def do_GET(self):self.respond(200,{'status':'staging'}) if self.path=='/health' else self.respond(404,{'error':'not found'})
 def do_POST(self):
  if self.path!='/run':return self.respond(404,{'error':'not found'})
  matches=[t for t in TENANTS if hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+t[0])]
  if len(matches)!=1:return self.respond(401,{'error':'authentication required'})
  if not SLOTS.acquire(False):return self.respond(429,{'error':'busy'})
  try:
   _,d,k,backend=matches[0]
   if self.headers.get('Transfer-Encoding') or len(self.headers.get_all('Content-Length',[]))!=1 or self.headers.get_content_type()!='application/json':raise ValueError('headers')
   n=int(self.headers['Content-Length']);
   if not 0<n<=200000:raise ValueError('length')
   raw=self.rfile.read(n)
   if len(raw)!=n:raise ValueError('truncated')
   q=json.loads(raw)
   if not isinstance(q,dict) or set(q)!={'id','expected','text','rgb_b64','pcm_b64'}:raise ValueError('fields')
   if not isinstance(q['id'],str) or type(q['expected']) is not int or not 0<=q['expected']<=256 or not isinstance(q['text'],str):raise ValueError('types')
   if not q['id'] or len(q['id'])>64 or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in q['id']):raise ValueError('id')
   tx=q['text'].encode();rgb=base64.b64decode(q['rgb_b64'],validate=True);pcm=base64.b64decode(q['pcm_b64'],validate=True)
   if not(len(tx)<=65536 and len(rgb)==3072 and 2<=len(pcm)<=32000 and len(pcm)%2==0):raise ValueError('modality')
   with tempfile.TemporaryDirectory() as temp:
    p=pathlib.Path(temp)
    for name,value in [('text',tx),('rgb',rgb),('pcm',pcm)]:(p/name).write_bytes(value)
    exe=ROOT/('production_cuda' if backend=='cuda' else 'production')
    argv=[str(exe),'run',str(d),str(k),q['id'],str(q['expected']),temp,'4',backend]
    with subprocess.Popen(argv,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True) as child:
     try:stdout,stderr=child.communicate(timeout=90)
     except subprocess.TimeoutExpired:
      try:os.killpg(child.pid,signal.SIGKILL)
      except ProcessLookupError:pass
      child.communicate();raise
     r=subprocess.CompletedProcess(argv,child.returncode,stdout,stderr)
    if r.returncode:
     status=409 if 'version conflict' in r.stderr or 'idempotency conflict' in r.stderr else 503
     return self.respond(status,{'error':'retry same id and input; inspect if conflict'})
    out=dict(s.split('=',1) for s in r.stdout.strip().splitlines());out['rgba_b64']=base64.b64encode((p/'rgba.out').read_bytes()).decode();out['pcm_b64']=base64.b64encode((p/'pcm.out').read_bytes()).decode();return self.respond(200,out)
  except (ValueError,TypeError,KeyError):return self.respond(400,{'error':'invalid request'})
  except (OSError,subprocess.TimeoutExpired):return self.respond(503,{'error':'uncertain outcome; retry same id and input'})
  finally:SLOTS.release()
if __name__=='__main__':
 s=ThreadingHTTPServer((HOST,PORT),Handler);cert=os.environ.get('DM_TLS_CERT');key=os.environ.get('DM_TLS_KEY')
 if cert and key:
  ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);ctx.minimum_version=ssl.TLSVersion.TLSv1_2;ctx.load_cert_chain(cert,key);s.socket=ctx.wrap_socket(s.socket,server_side=True)
 elif HOST!='127.0.0.1':raise RuntimeError('TLS required off loopback')
 s.serve_forever()
