"""Opt-in HTTPS smoke test for a specified Render commit. No redirects or user data."""
from hashlib import sha256
from http.client import HTTPSConnection
import json
import os
import re
import secrets
import threading
import time

# Public service pinned to the deployment that owns the API key.
HOST = "jarvis-x-omega3-cloud-vm.onrender.com"


def start(revision):
    if (os.getenv("RENDER_EXTERNAL_HOSTNAME") == HOST
            and re.fullmatch("[0-9a-f]{40}", revision)
            and os.getenv("JX_PROBE_REVISION") == revision):
        threading.Thread(target=verify, args=(revision,), daemon=True).start()


def request(path, body=None, auth=False, vm=False):
    headers = {"Cache-Control": "no-cache"}
    if auth:
        headers["Authorization"] = "Bearer " + os.environ["JX_API_KEY"]
    if vm:
        headers["X-JX-Token"] = os.environ["JX_API_TOKEN"]
    conn = HTTPSConnection(HOST, timeout=8)
    try:
        conn.request("GET" if body is None else "POST", path, body, headers)
        res = conn.getresponse()
        data = res.read(180000)
        if auth and res.status == 200 and sha256(data).hexdigest() != res.getheader("X-JX-SHA256"):
            raise ValueError("response digest")
        return res.status, data
    finally:
        conn.close()


def verify(revision):
    for delay in (8, 6, 10, 15, 20, 30):
        time.sleep(delay)
        try:
            status, data = request("/v1/runtime")
            if status != 200 or json.loads(data)["commit"] != revision:
                continue
            plain = secrets.token_bytes(131071)
            denied, _ = request("/v1/encode", b"test")
            if denied != 401:
                raise ValueError("missing authentication gate")
            enc, archive = request("/v1/encode", plain, True)
            if enc != 200 or not archive.startswith(b"JX3D0002"):
                raise ValueError("encode")
            dec, out = request("/v1/decode", archive, True)
            if dec != 200 or out != plain:
                raise ValueError("reconstruction")
            bad, _ = request("/v1/decode", archive[:-1], True)
            if bad != 422:
                raise ValueError("truncation")
            vm_result = "vm=disabled"
            if os.environ.get("JX_API_TOKEN"):
                path = "/v1/read?x=4294967295&y=0&z=0"
                forbidden, _ = request(path)
                valid, data = request(path, vm=True)
                if forbidden != 403 or valid != 200 or json.loads(data)["x"] != 4294967295:
                    raise ValueError("VM access control")
                vm_result = "vm_unauth=403 vm_read=200"
            print("HTTPS PROBE PASS", revision, "bytes=131071 unauth=401 encode=200 "
                  "decode=200 truncated=422", vm_result,
                  "sha256="+sha256(plain).hexdigest(), flush=True)
            return
        except Exception as exc:
            print("HTTPS PROBE retry", type(exc).__name__, flush=True)
    print("HTTPS PROBE UNVERIFIED", revision, flush=True)
