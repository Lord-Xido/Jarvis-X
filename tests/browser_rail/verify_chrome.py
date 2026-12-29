#!/usr/bin/env python3
"""Real Chrome, local fixture only. No Selenium install, credentials or cloud API."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "examples/browser-omega3/index.html"
TABS = 10
STEPS = 1000


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def wait_for(fn, seconds=20):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = fn()
        if result:
            return result
        time.sleep(0.1)
    raise TimeoutError("condition not satisfied")


def independent_decode(packet):
    require(packet[:4] == b"JX3D" and len(packet) >= 8, "bad header")
    expected = int.from_bytes(packet[4:8], "little")
    require(expected <= 25_000_000, "size limit")
    i, out = 8, bytearray()
    while i < len(packet):
        require(i + 2 <= len(packet), "truncated packet")
        kind, n = packet[i:i+2]
        i += 2
        require(n and len(out) + n <= expected, "bad run length")
        if kind == 0:
            require(i + n <= len(packet), "truncated literal")
            out.extend(packet[i:i+n])
            i += n
        elif kind == 1:
            require(i < len(packet), "truncated run")
            out.extend(bytes([packet[i]]) * n)
            i += 1
        else:
            raise AssertionError("unknown kind")
    require(len(out) == expected, "decoded length")
    return bytes(out)


class Driver:
    def __init__(self, port):
        self.base = f"http://127.0.0.1:{port}"
        self.session = None

    def request(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(self.base + path, data=data, method=method,
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=90) as response:
            return json.load(response)["value"]

    def call(self, method, path, body=None):
        return self.request(method, f"/session/{self.session}{path}", body)

    def js(self, script, *args):
        return self.call("POST", "/execute/sync", {"script": script, "args": args})

    def navigate(self):
        self.call("POST", "/url", {"url": APP.as_uri()})
        require(self.js("return typeof step === 'function' && state.length === 512"),
                "initial actual browser document")

    def switch(self, handle):
        self.call("POST", "/window", {"handle": handle})

    def find(self, css):
        value = self.call("POST", "/element", {"using": "css selector", "value": css})
        return value["element-6066-11e4-a52e-4f735466cecf"]

    def click(self, css):
        self.call("POST", f"/element/{self.find(css)}/click", {})


def snapshot(d):
    return d.js("return {iteration,commits,rollbacks,side, running, "
                "valid:state.every(x=>Number.isFinite(x)&&x>=0&&x<=1), "
                "state:Array.from(new Uint8Array(state.buffer))}")


def main():
    require(APP.is_file(), "app missing")
    chrome = shutil.which("google-chrome") or shutil.which("google-chrome-stable")
    driver = shutil.which("chromedriver")
    if not driver and os.environ.get("CHROMEWEBDRIVER"):
        driver = str(Path(os.environ["CHROMEWEBDRIVER"]) / "chromedriver")
    require(chrome and driver and Path(driver).is_file(), "Chrome/ChromeDriver not installed")
    print(subprocess.check_output([chrome, "--version"], text=True).strip(), flush=True)
    print(subprocess.check_output([driver, "--version"], text=True).strip(), flush=True)
    with tempfile.TemporaryDirectory(prefix="jx-browser-rail-") as temp:
        root = Path(temp)
        downloads = root / "downloads"
        downloads.mkdir()
        fixture = root / "opaque.bin"
        # Nonempty deterministic binary with runs, literals and 255/256 boundaries.
        original = bytes(range(256)) * 4 + b"\0" * 256 + b"\xff" * 511 + bytes(range(256))
        fixture.write_bytes(original)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        d = Driver(port)
        driver_log = root / "driver.log"
        with driver_log.open("w") as log:
            proc = subprocess.Popen([driver, f"--port={port}", "--allowed-ips=127.0.0.1"],
                                    stdout=log, stderr=subprocess.STDOUT)
            try:
                def ready():
                    try:
                        return d.request("GET", "/status").get("ready")
                    except OSError:
                        return False
                wait_for(ready)
                sess = d.request("POST", "/session", {"capabilities": {"alwaysMatch": {
                    "browserName": "chrome",
                    "goog:chromeOptions": {
                        "binary": chrome,
                        "args": ["--headless=new", "--disable-background-networking",
                                 "--no-first-run", "--disable-dev-shm-usage",
                                 "--window-size=1440,1000"],
                        "prefs": {"download.default_directory": str(downloads),
                                  "download.prompt_for_download": False,
                                  "download.directory_upgrade": True}
                    }
                }}})
                d.session = sess["sessionId"]
                print("BROWSER_CAPABILITIES", json.dumps({
                    "browserName": sess["capabilities"]["browserName"],
                    "browserVersion": sess["capabilities"]["browserVersion"]
                }), flush=True)
                d.call("POST", "/timeouts", {"script": 60000, "pageLoad": 30000})
                d.navigate()
                d.click("#verify")
                require(d.js("return $('codec').textContent") == "PASS", "default codec")
                # Real file input and download; independent Python byte reconstruction.
                element = d.find("#file")
                d.call("POST", f"/element/{element}/value",
                       {"text": str(fixture), "value": list(str(fixture))})
                wait_for(lambda: d.js("return original.length") == len(original))
                d.click("#verify")
                require(d.js("return $('codec').textContent") == "PASS", "uploaded codec")
                d.click("#download")
                packet = downloads / "encoded.jx3d"
                wait_for(packet.is_file)
                packed = packet.read_bytes()
                require(independent_decode(packed) == original, "independent byte recovery")
                print("FILE_ROUNDTRIP", len(original), len(packed),
                      hashlib.sha256(original).hexdigest(), flush=True)
                # Actual JS codec edge cases and malformed packets.
                check = d.js("""
                    let roundtrips=0, rejected=0;
                    for(const n of [0,1,2,3,4,254,255,256,511,512,1024]){
                      for(const f of [i=>i&255,i=>173,i=>Math.floor(i/3)&255]){
                        const a=Uint8Array.from({length:n},(_,i)=>f(i));
                        if(!equal(a,decode(encode(a))))throw Error('roundtrip');
                        roundtrips++;
                      }
                    }
                    const H=[74,88,51,68,1,0,0,0];
                    for(const x of [[0],[...H,0],[...H,0,0],
                        [...H,1,2,255],[...H,0,1],[...H,1,1],
                        [...H,2,1,0],[...H], [74,88,51,68,255,255,255,255]]){
                      let thrown=false;try{decode(Uint8Array.from(x))}catch{thrown=true}
                      if(!thrown)throw Error('malformed accepted');rejected++;
                    }
                    return {roundtrips,rejected};
                """)
                require(check == {"roundtrips": 33, "rejected": 9}, "codec counts")
                print("CODEC_EDGE_CASES", json.dumps(check), flush=True)
                # Exercise the visible run, pause and step controls with the frame loop.
                d.click("#run")
                wait_for(lambda: d.js("return iteration") >= 1)
                d.click("#pause")
                require(not snapshot(d)["running"], "pause did not stop")
                d.click("#reset")
                d.click("#step")
                committed = snapshot(d)
                require(committed["iteration"] == 1 and committed["commits"] == 1,
                        "visible step did not commit")
                d.click("#inject")
                d.click("#step")
                rolled = snapshot(d)
                require(rolled["iteration"] == 2 and rolled["rollbacks"] == 1 and
                        rolled["commits"] == 1 and rolled["state"] == committed["state"],
                        "rollback altered committed bytes")
                d.click("#generate")
                d.click("#save")
                png = downloads / "jarvis_generated.png"
                wait_for(png.is_file)
                require(png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", "PNG signature")

                # Ten actual tabs in one Chrome session. Deterministic sequential
                # batches in each tab, not a claim of ten concurrent 60 FPS games.
                first = d.call("GET", "/window")
                handles = [first]
                for _ in range(TABS-1):
                    h = d.call("POST", "/window/new", {"type": "tab"})["handle"]
                    d.switch(h)
                    d.navigate()
                    handles.append(h)
                totals = {"commits": 0, "rollbacks": 0, "iterations": 0}
                started = time.monotonic()
                for i, h in enumerate(handles):
                    d.switch(h)
                    start = snapshot(d)
                    require(start["iteration"] == (2 if i == 0 else 0), "tab state leaked")
                    # The first tab already has its rollback; inject once in each other tab.
                    d.js("""
                        if(arguments[0]){ $('inject').checked=true; step(); }
                        while(iteration<1000)step();
                        step(); draw();
                    """, i != 0)
                    s = snapshot(d)
                    require(s["iteration"] == STEPS and s["commits"] == STEPS-1
                            and s["rollbacks"] == 1 and s["valid"], f"tab {i} verification")
                    require(d.js("return $('stage').textContent") == "COMPLETE", "completion HUD")
                    for k in totals:
                        totals[k] += s[k if k != "iterations" else "iteration"]
                    print("TAB", i+1, "commits", s["commits"], "rollbacks", s["rollbacks"],
                          "state_sha256", hashlib.sha256(bytes(s["state"])).hexdigest(), flush=True)
                require(totals == {"commits": 9990, "rollbacks": 10, "iterations": 10000},
                        "aggregate verification")
                require(len(d.call("GET", "/window/handles")) == TABS, "tab count")
                d.switch(first)
                require(snapshot(d)["iteration"] == STEPS, "first tab not retained")
                print("BROWSER_RAIL_PASS", json.dumps({"tabs": TABS, **totals,
                      "seconds_sequential_batches": round(time.monotonic()-started, 3),
                      "file_bytes_verified": len(original), "codec_edges": check}), flush=True)
            except Exception:
                log.flush()
                print(driver_log.read_text(errors="replace")[-6000:], flush=True)
                raise
            finally:
                if d.session:
                    try:
                        d.call("DELETE", "")
                    except Exception:
                        pass
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    main()
