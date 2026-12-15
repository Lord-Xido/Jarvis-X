"""Trusted worker. Loopback HTTP for tests; TLS for explicitly configured remote binds."""
import os, sys, hmac, subprocess, pathlib, ssl, struct
if not __debug__:raise RuntimeError('optimized Python mode is unsupported')
from http.server import BaseHTTPRequestHandler, HTTPServer
ROOT=pathlib.Path(__file__).resolve().parent
TOKEN=pathlib.Path(sys.argv[1]).read_bytes().hex();PORT=int(sys.argv[2]);HOST=os.environ.get('DM_BIND','127.0.0.1')
if len(TOKEN)!=64:raise ValueError('token length')
class Handler(BaseHTTPRequestHandler):
 def setup(self):super().setup();self.connection.settimeout(10)
 def send(self,status,b=b''):
  self.send_response(status);self.send_header('Content-Length',str(len(b)));self.send_header('Connection','close');self.end_headers();self.wfile.write(b)
 def do_POST(self):
  if self.path!='/shard':return self.send(404)
  if not hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+TOKEN):return self.send(401)
  try:
   if self.headers.get('Transfer-Encoding') or len(self.headers.get_all('Content-Length',[]))!=1:raise ValueError()
   n=int(self.headers['Content-Length']);assert 36<=n<=2800036
   b=self.rfile.read(n);assert len(b)==n and n==36+28*struct.unpack_from('<I',b)[0]
   p=subprocess.run([str(ROOT/'shard')],input=b,capture_output=True,timeout=15)
   if p.returncode:return self.send(422)
   return self.send(200,p.stdout)
  except (ValueError,AssertionError,TimeoutError,subprocess.TimeoutExpired):return self.send(400)
if __name__=='__main__':
 s=HTTPServer((HOST,PORT),Handler)
 cert=os.environ.get('DM_TLS_CERT');key=os.environ.get('DM_TLS_KEY')
 if cert and key:
  ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);ctx.minimum_version=ssl.TLSVersion.TLSv1_2;ctx.load_cert_chain(cert,key);s.socket=ctx.wrap_socket(s.socket,server_side=True)
 elif HOST!='127.0.0.1':raise RuntimeError('TLS required off loopback')
 s.serve_forever()
