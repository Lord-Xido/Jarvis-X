"""Bounded, local HTTP job gateway. Not an Internet-hardened service."""
import base64, concurrent.futures, json, os, pathlib, subprocess, tempfile, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ROOT=pathlib.Path(__file__).resolve().parent
SLOTS=threading.BoundedSemaphore(2)
class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data):
        b=json.dumps(data).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
    def do_GET(self):
        if self.path=='/health':self.reply(200,{'status':'ready','max_concurrent_jobs':2})
        else:self.reply(404,{'error':'not found'})
    def do_POST(self):
        if self.path!='/run':return self.reply(404,{'error':'not found'})
        if not SLOTS.acquire(blocking=False):return self.reply(429,{'error':'busy'})
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=200000:raise ValueError('request length')
            self.connection.settimeout(15)
            obj=json.loads(self.rfile.read(n)); text=obj['text'].encode('utf-8'); rgb=base64.b64decode(obj['rgb_b64'],validate=True); pcm=base64.b64decode(obj['pcm_b64'],validate=True)
            seed=obj.get('seed',20261215); steps=obj.get('steps',12); workers=obj.get('workers',4)
            if any(type(v) is not int for v in (seed,steps,workers)) or not(0<=seed<2**64 and 2<=steps<=32 and 1<=workers<=4):raise ValueError('parameter bounds')
            if not(len(text)<=65536 and len(rgb)==3072 and 2<=len(pcm)<=32000 and len(pcm)%2==0):raise ValueError('input bounds')
            with tempfile.TemporaryDirectory(prefix='dmjob_') as p:
                d=pathlib.Path(p)
                for name,data in [('input.txt',text),('rgb.raw',rgb),('pcm.raw',pcm)]: (d/name).write_bytes(data)
                proc=subprocess.run([str(ROOT/'vm'),'input.txt','rgb.raw','pcm.raw',str(seed),str(steps),str(workers)],cwd=d,capture_output=True,timeout=45,check=True)
                r=json.loads(proc.stdout);r['trace']=[json.loads(l) for l in (d/'trace.jsonl').read_text().splitlines()];r['outputs']={name:base64.b64encode((d/name).read_bytes()).decode() for name in ('panel.ppm','tile.ppm','output.wav')};self.reply(200,r)
        except (KeyError,TypeError,ValueError,UnicodeError) as e:self.reply(400,{'error':'invalid request','detail':str(e)})
        except subprocess.TimeoutExpired:self.reply(504,{'error':'compute timeout'})
        except (subprocess.CalledProcessError,OSError):self.reply(500,{'error':'execution failed'})
        finally:SLOTS.release()
if __name__=='__main__':
    port=int(os.environ.get('PORT','8765'));host=os.environ.get('HOST','127.0.0.1');ThreadingHTTPServer((host,port),Handler).serve_forever()
