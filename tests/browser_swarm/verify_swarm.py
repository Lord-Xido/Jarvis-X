#!/usr/bin/env python3
"""Bounded 10-Chrome / 100-tab fixture swarm with verified checkpoint replay."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.error import URLError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/browser_rail"))
from verify_chrome import Driver, independent_decode, require, wait_for, APP

BROWSERS, TABS, STEPS, QUANTUM = 10, 10, 1000, 250
MIN_FREE = 768 * 1024**2
LOCK = threading.Lock()
peak_rss = 0
min_headroom = 2**63 - 1
peak_inflight = inflight = 0
stop = threading.Event()
resource_failure = []


def sha(b):
    return hashlib.sha256(b).hexdigest()


def headroom():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":")
        mem[k] = int(v.split()[0]) * 1024
    available = mem["MemAvailable"]
    # On cgroup-v2 runners use the stricter host/cgroup value.
    p = Path("/sys/fs/cgroup")
    try:
        lim = (p / "memory.max").read_text().strip()
        if lim != "max":
            available = min(available, max(0, int(lim) - int((p / "memory.current").read_text())))
    except (OSError, ValueError):
        pass
    return available


def memory_guard():
    global min_headroom
    available = headroom()
    with LOCK:
        min_headroom = min(min_headroom, available)
    require(available >= MIN_FREE, f"memory guard stopped at {available//1024**2} MiB free")


def tree_rss(roots):
    # Sum resident pages of each unique descendant. Shared pages may be
    # counted more than once; this is not an exclusive physical RAM measure.
    parents, rss = {}, {}
    for f in Path("/proc").glob("[0-9]*/stat"):
        try:
            s = f.read_text()
            fields = s[s.rfind(")") + 2:].split()
            pid = int(f.parent.name)
            parents[pid] = int(fields[1])
            rss[pid] = int(fields[21]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            continue
    selected = set(roots)
    while True:
        new = {p for p, parent in parents.items() if parent in selected}
        if new <= selected:
            break
        selected |= new
    return sum(max(0, rss.get(p, 0)) for p in selected)


@dataclass(frozen=True)
class Checkpoint:
    marker: str
    revision: int
    iteration: int
    commits: int
    rollbacks: int
    packet: bytes
    raw_sha: str
    packet_sha: str


def validate(c):
    require(sha(c.packet) == c.packet_sha, "checkpoint packet hash")
    raw = independent_decode(c.packet)
    require(len(raw) == 8**3 * 4 and sha(raw) == c.raw_sha, "state bytes or shape")
    require(c.commits + c.rollbacks == c.iteration, "checkpoint counters")
    return raw


class Ledger:
    """Single coordinator; immutable parent revision and verified state digest."""
    def __init__(self):
        self.cells = {}

    def commit(self, expected, c):
        if c.marker in self.cells:
            require(self.cells[c.marker].revision == expected, "stale checkpoint revision")
        else:
            require(expected == -1, "missing parent")
        require(c.revision == expected + 1, "candidate revision")
        validate(c)
        self.cells[c.marker] = c

    def get(self, marker):
        return self.cells[marker]


class Browser:
    def __init__(self, i, root, chrome, driver):
        self.i = i
        self.root = root / f"browser-{i:02d}"
        self.root.mkdir()
        self.profile = self.root / "profile"
        self.chrome, self.driver = chrome, driver
        self.proc = self.d = self.log = None
        self.handles = {}
        self.debug = None
        self.browser_pid = None

    def close(self):
        if self.d and self.d.session:
            try:
                self.d.call("DELETE", "")
            except Exception:
                pass
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self.log:
            self.log.close()

    def switch(self, marker):
        self.d.switch(self.handles[marker])
        require(self.d.js("return window.__jxFixtureTab") == marker, "tab marker mismatch")

    def initialize_tab(self, marker, handle):
        self.d.switch(handle)
        self.d.navigate()
        self.d.js("window.__jxFixtureTab=arguments[0];", marker)
        self.handles[marker] = handle

    def launch(self):
        memory_guard()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.d = Driver(port)
        self.log = (self.root / "driver.log").open("w")
        self.proc = subprocess.Popen([self.driver, f"--port={port}", "--allowed-ips=127.0.0.1"],
                                     stdout=self.log, stderr=subprocess.STDOUT)
        def ready():
            try:
                return self.d.request("GET", "/status").get("ready")
            except OSError:
                return False
        wait_for(ready, 30)
        session = self.d.request("POST", "/session", {"capabilities": {"alwaysMatch": {
            "browserName": "chrome",
            "goog:chromeOptions": {"binary": self.chrome,
                "args": ["--headless=new", "--disable-background-networking", "--no-first-run",
                         "--disable-dev-shm-usage", "--window-size=900,700",
                         f"--user-data-dir={self.profile}"]}
        }}})
        self.d.session = session["sessionId"]
        caps = session["capabilities"]
        self.debug = caps.get("goog:chromeOptions", {}).get("debuggerAddress")
        self.browser_pid = caps.get("goog:processID")
        # ChromeDriver does not expose processID uniformly, so resolve the unique
        # top-level Chrome process from its actual command line if necessary.
        if not self.browser_pid:
            target = f"--user-data-dir={self.profile}".encode()
            found = []
            for command in Path("/proc").glob("[0-9]*/cmdline"):
                try:
                    args = command.read_bytes().split(b"\0")
                    if target in args and not any(a.startswith(b"--type=") for a in args):
                        found.append(int(command.parent.name))
                except OSError:
                    continue
            require(len(found) == 1, f"cannot identify unique Chrome pid: {found}")
            self.browser_pid = found[0]
        self.d.call("POST", "/timeouts", {"script": 60000, "pageLoad": 30000})
        h = self.d.call("GET", "/window")
        for t in range(TABS):
            if t:
                memory_guard()
                h = self.d.call("POST", "/window/new", {"type": "tab"})["handle"]
            self.initialize_tab(f"B{self.i:02d}T{t:02d}", h)
        require(len(self.d.call("GET", "/window/handles")) == TABS, "actual tab count")
        print("BROWSER_READY", self.i, "pid", self.browser_pid, "tabs", len(self.handles),
              "version", caps["browserVersion"], flush=True)

    def capture(self, marker, rev):
        x = self.d.js("""
          return {marker:window.__jxFixtureTab, iteration, commits, rollbacks,
                  valid:state.length===512 && state.every(a=>Number.isFinite(a)&&a>=0&&a<=1),
                  raw:Array.from(new Uint8Array(state.buffer)),
                  packet:Array.from(encode(new Uint8Array(state.buffer)))};
        """)
        require(x["marker"] == marker and x["valid"], "invalid live state")
        raw, packet = bytes(x["raw"]), bytes(x["packet"])
        require(independent_decode(packet) == raw, "independent live checkpoint decode")
        c = Checkpoint(marker, rev, x["iteration"], x["commits"], x["rollbacks"],
                       packet, sha(raw), sha(packet))
        validate(c)
        return c

    def initial(self):
        result = []
        for marker in self.handles:
            self.switch(marker)
            x = self.capture(marker, 0)
            require(x.iteration == 0 and x.commits == 0 and x.rollbacks == 0, "initial state")
            result.append(x)
        return result

    def execute(self, target, parents, barrier):
        global inflight, peak_inflight
        barrier.wait(timeout=60)
        result = []
        for marker, parent in parents.items():
            memory_guard()
            require(not stop.is_set(), "scheduler halted")
            self.switch(marker)
            pre = self.capture(marker, parent.revision)
            require(pre == parent, "parent checkpoint did not match live browser")
            with LOCK:
                inflight += 1
                peak_inflight = max(peak_inflight, inflight)
            try:
                result_fault = self.d.js("""
                  const target=arguments[0];
                  let rollbackVerified=false;
                  if(iteration===0){
                    step();
                    const prior=Array.from(new Uint8Array(state.buffer));
                    const c=commits;
                    $('inject').checked=true;step();
                    rollbackVerified=commits===c&&rollbacks===1&&
                      equal(Uint8Array.from(prior),new Uint8Array(state.buffer));
                    if(!rollbackVerified)throw Error('fault rollback modified state');
                  }
                  while(iteration<target)step();
                  draw();
                  return rollbackVerified;
                """, target)
            finally:
                with LOCK:
                    inflight -= 1
            if parent.iteration == 0:
                require(result_fault is True, "rollback verification did not execute")
            c = self.capture(marker, parent.revision + 1)
            require(c.iteration == target and c.commits == target-1 and c.rollbacks == 1,
                    "quantum counts")
            result.append(c)
        return result

    def recover_one(self, parent):
        marker = parent.marker
        validate(parent)
        self.switch(marker)
        require(self.capture(marker, parent.revision) == parent, "wrong tab to close")
        # Actual tab is destroyed and a new tab navigates to the same local fixture.
        self.d.call("DELETE", "/window")
        survivor = next(h for m, h in self.handles.items() if m != marker)
        self.d.switch(survivor)
        renewed = self.d.call("POST", "/window/new", {"type": "tab"})["handle"]
        self.initialize_tab(marker, renewed)
        require(self.d.js("return iteration") == 0, "replacement did not reset")
        self.d.js("""
          const packet=Uint8Array.from(arguments[0]);
          const raw=decode(packet);
          if(raw.length!==512*4)throw Error('bad state length');
          const candidate=new Float32Array(raw.buffer);
          if(!candidate.every(v=>Number.isFinite(v)&&v>=0&&v<=1))throw Error('invalid checkpoint');
          state=candidate;
          iteration=arguments[1];commits=arguments[2];rollbacks=arguments[3];
          running=false;update();generate();draw();
        """, list(parent.packet), parent.iteration, parent.commits, parent.rollbacks)
        require(self.capture(marker, parent.revision) == parent, "checkpoint replay changed state")
        require(len(self.d.call("GET", "/window/handles")) == TABS, "recovery lost tab")
        return marker


def main():
    global peak_rss
    chrome = shutil.which("google-chrome") or shutil.which("google-chrome-stable")
    driver = shutil.which("chromedriver")
    if not driver and os.environ.get("CHROMEWEBDRIVER"):
        driver = str(Path(os.environ["CHROMEWEBDRIVER"]) / "chromedriver")
    require(chrome and driver and Path(driver).is_file(), "browser tools missing")
    print("START", json.dumps({"browsers": BROWSERS, "tabs_per_browser": TABS,
           "steps": STEPS, "host_cpus": os.cpu_count(), "free_mib": headroom()//1024**2}), flush=True)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="jx-swarm-") as tmp:
        browsers = [Browser(i, Path(tmp), chrome, driver) for i in range(BROWSERS)]
        # Monitor resource headroom during concurrency, not just at endpoints.
        def monitor():
            global peak_rss
            while not stop.wait(.25):
                try:
                    memory_guard()
                    value = tree_rss([b.proc.pid for b in browsers if b.proc])
                    with LOCK:
                        peak_rss = max(peak_rss, value)
                except Exception as e:
                    resource_failure.append(str(e))
                    stop.set()
                    break
        mon = threading.Thread(target=monitor, daemon=True)
        mon.start()
        try:
            # Staged allocation keeps 100 tabs resident while bounding launch load.
            with ThreadPoolExecutor(max_workers=2) as launching:
                for _ in launching.map(lambda b: b.launch(), browsers):
                    memory_guard()
                    require(not stop.is_set(), "resource monitor stopped launch")
            require(len({b.browser_pid for b in browsers}) == BROWSERS, "Chrome process isolation")
            require(len({b.profile for b in browsers}) == BROWSERS, "profile isolation")
            require(len({b.debug for b in browsers}) == BROWSERS, "debug endpoint isolation")
            require(all(Path(f"/proc/{b.browser_pid}").exists() for b in browsers), "Chrome lifetime")
            require(sum(len(b.d.call("GET", "/window/handles")) for b in browsers)
                    == BROWSERS*TABS, "100 tabs not concurrently resident")
            ledger = Ledger()
            with ThreadPoolExecutor(max_workers=BROWSERS) as pool:
                for group in pool.map(lambda b: b.initial(), browsers):
                    for c in group:
                        ledger.commit(-1, c)
                require(len(ledger.cells) == BROWSERS*TABS, "ledger initial cardinality")
                recoveries = stale_reject = corrupt_reject = 0
                compute_start = time.monotonic()
                for target in range(QUANTUM, STEPS+1, QUANTUM):
                    barrier = threading.Barrier(BROWSERS)
                    futures = []
                    for b in browsers:
                        parents = {m: ledger.get(m) for m in b.handles}
                        futures.append(pool.submit(b.execute, target, parents, barrier))
                    for f in futures:
                        for c in f.result():
                            ledger.commit(c.revision-1, c)
                    require(not resource_failure, "resource monitor fault")
                    print("QUANTUM", target, "transactions", sum(c.iteration for c in ledger.cells.values()),
                          "peak_concurrent_rpc", peak_inflight,
                          "free_mib", headroom()//1024**2, flush=True)
                    if target == STEPS//2:
                        # Ensure malformed/stale coordinator proposals never replace committed state.
                        for c in list(ledger.cells.values()):
                            try:
                                ledger.commit(c.revision-1, c)
                            except AssertionError:
                                stale_reject += 1
                            else:
                                raise AssertionError("stale proposal was accepted")
                            bad = bytearray(c.packet)
                            bad[-1] ^= 1
                            bad_c = Checkpoint(c.marker, c.revision+1, c.iteration, c.commits,
                                               c.rollbacks, bytes(bad), c.raw_sha, c.packet_sha)
                            try:
                                ledger.commit(c.revision, bad_c)
                            except AssertionError:
                                corrupt_reject += 1
                            else:
                                raise AssertionError("corrupt proposal was accepted")
                            require(ledger.get(c.marker) == c, "failed proposal changed parent")
                        jobs = [pool.submit(b.recover_one, ledger.get(next(iter(b.handles))))
                                for b in browsers]
                        recovered = [job.result() for job in jobs]
                        recoveries = len(set(recovered))
                        print("RECOVERY", recoveries, "stale_reject", stale_reject,
                              "corrupt_reject", corrupt_reject, flush=True)
                seconds = time.monotonic()-compute_start
            totals = {k: sum(getattr(c,k) for c in ledger.cells.values())
                      for k in ("iteration", "commits", "rollbacks")}
            require(totals == {"iteration":100000, "commits":99900, "rollbacks":100}, "totals")
            require(recoveries == 10 and stale_reject == corrupt_reject == 100, "recovery totals")
            require(peak_inflight >= 2, "no observed overlapping cross-browser RPC")
            require(len({c.raw_sha for c in ledger.cells.values()}) == 1, "final state differences")
            require(not resource_failure, f"resource fault: {resource_failure}")
            require(sum(len(b.d.call("GET", "/window/handles")) for b in browsers)==100,
                    "final tab residency")
            print("SWARM_PASS", json.dumps({
                "browsers":10, "tabs":100, **totals, "recovered_tabs":recoveries,
                "stale_rejected":stale_reject, "corrupt_rejected":corrupt_reject,
                "verified_checkpoints":100*(1+STEPS//QUANTUM),
                "peak_overlapping_execute_rpc":peak_inflight,
                "peak_sum_browser_tree_rss_mib":round(peak_rss/1024**2,2),
                "min_memory_headroom_mib":round(min_headroom/1024**2,2),
                "scheduler_seconds_including_recovery":round(seconds,3),
                "total_seconds":round(time.monotonic()-started,3),
                "final_state_sha256":next(iter(ledger.cells.values())).raw_sha
            }), flush=True)
        except Exception:
            print("SWARM_BLOCKED", json.dumps({"resident_browser_count":sum(bool(b.d and b.d.session) for b in browsers),
                "tabs_opened":sum(len(b.handles) for b in browsers),
                "peak_tree_rss_mib":round(peak_rss/1024**2,2),
                "resource_failure":resource_failure}), flush=True)
            for b in browsers:
                if b.log:
                    b.log.flush()
                    print("DRIVER_TAIL", b.i, (b.root/"driver.log").read_text(errors="replace")[-1000:], flush=True)
            raise
        finally:
            stop.set()
            mon.join(timeout=3)
            with ThreadPoolExecutor(max_workers=4) as closing:
                list(closing.map(lambda b: b.close(), browsers))


if __name__ == "__main__":
    main()
