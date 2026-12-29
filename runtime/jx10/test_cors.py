import http.client,json,threading,unittest
from http.server import ThreadingHTTPServer
import api
O=api.ROM_BROWSER_ORIGIN
class CorsTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  api.state.update(status='ready',verification='PASS',virtual_container='PASS')
  cls.server=ThreadingHTTPServer(('127.0.0.1',0),api.Handler)
  cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
 @classmethod
 def tearDownClass(cls):
  cls.server.shutdown();cls.server.server_close();cls.thread.join()
 def setUp(self):
  api.state.update(status='ready',verification='PASS',virtual_container='PASS')
 def req(self,path='/healthz',origins=(),method='GET'):
  c=http.client.HTTPConnection('127.0.0.1',self.server.server_port,timeout=3)
  c.putrequest(method,path)
  for origin in origins:c.putheader('Origin',origin)
  c.endheaders();r=c.getresponse();body=r.read();h={k.lower():v for k,v in r.getheaders()};status=r.status;c.close()
  return status,h,body
 def allowed(self,path):
  status,h,body=self.req(path,[O])
  self.assertEqual(status,200);self.assertEqual(h['access-control-allow-origin'],O)
  self.assertEqual(h['vary'],'Origin');self.assertNotIn('access-control-allow-credentials',h)
  self.assertEqual(h['cache-control'],'no-store');self.assertEqual(int(h['content-length']),len(body))
  self.assertEqual(json.loads(body)['status'],'ready')
  return body
 def test_allowed_health(self):self.allowed('/healthz')
 def test_allowed_status(self):self.allowed('/v1/status')
 def test_no_origin(self):
  for p in ['/healthz','/v1/status']:
   code,h,b=self.req(p);self.assertEqual(code,200);self.assertEqual(h['vary'],'Origin');self.assertNotIn('access-control-allow-origin',h)
 def test_unauthorized_origin(self):
  for o in ['https://example.invalid','null',O+'.evil.test','http://jarvis-x-rom-browser.lord-xido.chatgpt.site',O+'/',O+':443','*']:
   with self.subTest(origin=o):
    code,h,_=self.req('/healthz',[o]);self.assertEqual(code,200);self.assertNotIn('access-control-allow-origin',h)
 def test_duplicate_origin(self):
  for origins in [[O,O],[O,'https://example.invalid'],['https://example.invalid',O]]:
   self.assertNotIn('access-control-allow-origin',self.req('/healthz',origins)[1])
 def test_combined_origin(self):self.assertNotIn('access-control-allow-origin',self.req('/healthz',[O+', https://example.invalid'])[1])
 def test_other_paths(self):
  for path,code in [('/',200),('/v1/status?x=1',404),('/v1/status/',404),('/secret',404)]:
   r,h,b=self.req(path,[O]);self.assertEqual(r,code);self.assertNotIn('access-control-allow-origin',h)
 def test_fail_status(self):
  api.state.update(status='running',verification='pending')
  code,h,b=self.req('/healthz',[O])
  self.assertEqual(code,503);self.assertEqual(h['access-control-allow-origin'],O);self.assertEqual(json.loads(b)['status'],'running')
 def test_error_status(self):
  api.state.update(status='error',verification='FAIL')
  code,h,b=self.req('/v1/status',[O])
  self.assertEqual(code,200);self.assertEqual(h['access-control-allow-origin'],O);self.assertEqual(json.loads(b)['verification'],'FAIL')
 def test_methods(self):
  for m in ['POST','PUT','DELETE','OPTIONS','HEAD']:
   code,h,_=self.req('/healthz',[O],method=m);self.assertEqual(code,501);self.assertNotIn('access-control-allow-origin',h)
 def test_body_unchanged(self):
  for path in ['/healthz','/v1/status']:
   a=self.req(path,[O]);b=self.req(path)
   self.assertEqual(a[0],b[0]);self.assertEqual(a[2],b[2])
 def test_no_broad_permission(self):
  _,h,_=self.req('/healthz',[O])
  self.assertEqual([k for k in h if k.startswith('access-control-')],['access-control-allow-origin'])
if __name__=='__main__':unittest.main()
