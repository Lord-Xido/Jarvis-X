import os, json, subprocess, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
PORT=int(os.environ.get("PORT","10000"))
state={"status":"starting","version":"v10.0","verification":"pending"}
lock=threading.Lock()
def compute():
    with lock:
        state["status"]="running"
        try:
            with tempfile.TemporaryDirectory(prefix="jx10-") as d:
                result=subprocess.run(["/opt/jx10"],cwd=d,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=180)
                if result.returncode!=0 or "reverse=PASS" not in result.stdout:
                    raise RuntimeError("C++ verification failed: "+result.stderr[-300:])
                from pathlib import Path
                if (Path(d)/"frame.rgb").stat().st_size != 80640000: raise RuntimeError("frame size")
                if (Path(d)/"residuals.bin").stat().st_size != 4096000: raise RuntimeError("residual size")
                state.update(status="ready",verification="PASS",result=result.stdout.strip(),checked_at=int(time.time()))
        except Exception as e: state.update(status="error",verification="FAIL",error=str(e))
threading.Thread(target=compute,daemon=True).start()
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path=="/healthz":
            code=200 if state["status"]=="ready" else 503
            body={"status":state["status"],"verification":state["verification"]}
        elif self.path in ("/","/v1/status"):
            code=200;body=dict(state)
        else:
            code=404;body={"error":"not found"}
        data=json.dumps(body).encode()
        self.send_response(code);self.send_header("Content-Type","application/json")
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(data)));self.end_headers();self.wfile.write(data)
ThreadingHTTPServer(("0.0.0.0",PORT),Handler).serve_forever()
