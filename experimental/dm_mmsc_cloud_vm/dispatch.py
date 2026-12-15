"""Partition the native affine batch into independent HTTPS worker requests."""
import concurrent.futures, json, pathlib, struct, sys, urllib.request, urllib.parse, ssl, os
if not __debug__:raise RuntimeError('optimized Python mode is unsupported')
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,*args,**kwargs):raise ValueError('redirect forbidden')
config=json.loads(pathlib.Path(os.environ['DM_SHARDS']).read_text());assert 1<=len(config)<=8
raw=pathlib.Path(sys.argv[1]).read_bytes();n=struct.unpack_from('<I',raw)[0];assert n<=100000 and len(raw)==36+28*n

def run(i):
 endpoint=config[i];a=n*i//len(config);b=n*(i+1)//len(config);u=urllib.parse.urlparse(endpoint['url']);assert not u.username and not u.password and not u.query and not u.fragment and u.path=='/shard'
 assert u.scheme=='https' or (u.scheme=='http' and u.hostname=='127.0.0.1')
 token=pathlib.Path(endpoint['token_file']).read_bytes().hex();assert len(token)==64
 data=struct.pack('<I',b-a)+raw[4:36]+raw[36+28*a:36+28*b]
 req=urllib.request.Request(endpoint['url'],data,{'Authorization':'Bearer '+token,'Content-Type':'application/octet-stream'})
 opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect(),urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=endpoint.get('ca_file'))))
 with opener.open(req,timeout=15) as resp:
  assert resp.status==200;out=resp.read(4*(b-a)+1);assert len(out)==4*(b-a);return out
with concurrent.futures.ThreadPoolExecutor(len(config)) as pool:out=b''.join(pool.map(run,range(len(config))))
pathlib.Path(sys.argv[2]).write_bytes(out)
