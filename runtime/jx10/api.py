import os, json, subprocess, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
PORT=int(os.environ.get("PORT","10000"))
state={"status":"starting","version":"v10.1","verification":"pending","virtual_container":"pending"}
lock=threading.Lock()
def compute():
    with lock:
        state["status"]="running"
        try:
            vm=subprocess.run(["/opt/jxvm"],capture_output=True,text=True,timeout=10)
            if vm.returncode!=0 or "virtual_container=PASS" not in vm.stdout:
                raise RuntimeError("virtual container self-test failed: "+vm.stderr[-300:])
            state["virtual_container"]="PASS"
            with tempfile.TemporaryDirectory(prefix="jx10-") as d:
                result=subprocess.run(["/opt/jx10"],cwd=d,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=180)
                if result.returncode!=0 or "reverse=PASS" not in result.stdout:
                    raise RuntimeError("C++ verification failed: "+result.stderr[-300:])
                from pathlib import Path
                if (Path(d)/"frame.rgb").stat().st_size != 80640000: raise RuntimeError("frame size")
                if (Path(d)/"residuals.bin").stat().st_size != 4096000: raise RuntimeError("residual size")
                state.update(status="ready",verification="PASS",result=result.stdout.strip(),checked_at=int(time.time()))
        except Exception as e: state.update(status="error",verification="FAIL",error=str(e))
# Browser telemetry is deliberately read-only and origin scoped.
# The configured origin is the user's existing owner-private ROM workbench.
ROM_BROWSER_ORIGIN = "https://jarvis-x-rom-browser.lord-xido.chatgpt.site"
ROM_BROWSER_PATHS = frozenset(("/healthz", "/v1/status"))
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path=="/healthz":
            code=200 if state["status"]=="ready" else 503
            body={"status":state["status"],"verification":state["verification"],"virtual_container":state["virtual_container"]}
        elif self.path in ("/","/v1/status"):
            code=200;body=dict(state)
        else:
            code=404;body={"error":"not found"}
        data=json.dumps(body).encode()
        self.send_response(code);self.send_header("Content-Type","application/json")
        self.send_header("Cache-Control","no-store")
        if self.path in ROM_BROWSER_PATHS:
            # A simple cross-origin GET has no preflight and sends no credentials.
            # Never reflect arbitrary origins, allow wildcards, or grant credentials.
            self.send_header("Vary","Origin")
            if self.headers.get_all("Origin", []) == [ROM_BROWSER_ORIGIN]:
                self.send_header("Access-Control-Allow-Origin",ROM_BROWSER_ORIGIN)
        self.send_header("Content-Length",str(len(data)));self.end_headers();self.wfile.write(data)
def main():
    threading.Thread(target=compute,daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0",PORT),Handler).serve_forever()

if __name__ == "__main__":
    main()
