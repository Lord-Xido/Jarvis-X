"""Run against an isolated test server. Never point this script at a live data store."""
from hashlib import sha256
import http.client
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import time
import zlib

KEY = os.environ["JX_API_KEY"]
VM = os.environ["JX_API_TOKEN"]
PORT = int(sys.argv[1])
BINARY = {"Authorization": "Bearer " + KEY, "Content-Type": "application/octet-stream"}
WRITE = {"X-JX-Token": VM, "Content-Type": "application/json"}


def expect(ok, name):
    if not ok:
        raise RuntimeError(name)


def request(method, path, status, data=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=10)
    try:
        c.request(method, path, data, headers or {})
        resp = c.getresponse()
        body = resp.read()
        expect(resp.status == status, f"{path} returned {resp.status}, expected {status}")
        expect(resp.getheader("Cache-Control") == "no-store", "cache policy")
        if resp.getheader("Content-Type") == "application/octet-stream":
            expect(resp.getheader("X-JX-SHA256") == sha256(body).hexdigest(), "response digest")
            return body
        return json.loads(body)
    finally:
        c.close()


def codec(path, data, status=200):
    return request("POST", "/v1/"+path, status, data, BINARY)


for attempt in range(60):
    try:
        expect(request("GET", "/healthz", 200)["status"] == "ok", "readiness")
        break
    except (ConnectionError, OSError):
        time.sleep(0.5)
else:
    raise RuntimeError("no HTTP readiness")

r = request("GET", "/v1/runtime", 200)
expect(r["register"] == "10469318036826752937" and r["blocks"] == 62, "startup verification")
expect(request("GET", "/v1/status", 200)["logical_cells"] == "2^96", "Morton96")
request("POST", "/v1/write", 403, b"{}")
request("POST", "/v1/commit", 403, b"", BINARY)
request("GET", "/v1/read?x=0&y=0&z=0", 403)
request("POST", "/v1/write", 400, b'{"x":0,"x":1,"y":0,"z":0,"value":1}', WRITE)
request("POST", "/v1/write", 400, b'{"x":0,"y":0,"z":0,"value":256}', WRITE)
fields = dict(x=4294967295, y=8, z=12345)
for value in (123, 42):
    data = json.dumps(dict(fields, value=value)).encode()
    expect(request("POST", "/v1/write", 200, data, WRITE)["value"] == value, "write")
    if value == 123:
        request("POST", "/v1/commit", 200, b"", WRITE)
request("POST", "/v1/rollback", 200, b"", WRITE)
expect(request("GET", "/v1/read?x=4294967295&y=8&z=12345", 200, None, WRITE)["value"] == 123,
       "rollback restored previous data")
expect(request("GET", "/v1/verify", 200)["verified"], "allocated page addresses")
print("HTTP PASS native VM, authentication, quota fields, commit and rollback")

request("POST", "/v1/encode", 401, b"test")
request("POST", "/v1/decode", 401, b"x", WRITE)
request("POST", "/v1/encode", 401, b"x", {"Authorization": "Bearer invalid"})
request("GET", "/v1/encode", 405)
request("POST", "/v1/other", 404, b"")
codec("encode", b"x" * 1048577, 413)
rng = random.Random(8128)
sample = rng.randbytes(1 << 20)
archive = codec("encode", sample)
expect(archive[:8] == b"JX3D0002" and len(archive) > len(sample), "incompressible edge")
expect(codec("decode", archive) == sample, "1 MiB roundtrip")
expect(codec("decode", codec("encode", b"")) == b"", "zero length")
print("HTTP PASS maximum input 1048576, encoded", len(archive), "empty input and 413")
codec("decode", archive[:-1], 422)
codec("decode", archive + b"x", 422)
codec("decode", archive[:8]+(1048577).to_bytes(8, "little")+archive[16:], 422)
codec("decode", archive[:-1] + bytes([archive[-1]^1]), 422)

# Exercise the quota independently of CPU speed.
seen = set()
for _ in range(12):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
    c.request("POST", "/v1/encode", b"a", BINARY)
    resp = c.getresponse()
    seen.add(resp.status)
    resp.read()
    c.close()
expect(429 in seen and seen <= {200,429}, "codec request budget")
time.sleep(1.7)
small = b"JX\x00" * 3333
z = zlib.compress(small, 1)
header = (b"JX3D0002" + struct.pack("<QQ", len(small),1) + sha256(small).hexdigest().encode()
          + struct.pack("<QQ",0,len(small)))
expect(codec("decode",header + struct.pack("<Q",len(z)) + z) == small, "legacy format")
codec("decode",header + struct.pack("<Q",len(z)+1) + z + b"x",422)
print("HTTP PASS corruption, truncation, expansion limit, unused bytes, quota and legacy format")

if len(sys.argv) > 2:
    time.sleep(1.1)
    with tempfile.TemporaryDirectory() as d:
        plain, packed, restored = [Path(d)/n for n in ("plain", "packed", "restored")]
        plain.write_bytes(sample)
        subprocess.run([sys.argv[2],"encode",plain,packed], check=True)
        expect(codec("decode",packed.read_bytes()) == sample, "legacy decode")
        packed.write_bytes(archive)
        subprocess.run([sys.argv[2],"decode",packed,restored], check=True)
        expect(restored.read_bytes() == sample, "legacy encode")
        print("ORIGINAL CANDIDATE PASS bidirectional compatibility")
