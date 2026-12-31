"""One ASGI worker owns the existing in-memory C++ VM. No executable uploads."""
import asyncio
import ctypes as ct
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.parse import parse_qsl

ROOT = Path(__file__).resolve().parent
PLAIN = 1 << 20
ARCHIVE = PLAIN + 4096
CODEC = {"/v1/encode", "/v1/decode"}
WRITES = {"/v1/write", "/v1/commit", "/v1/rollback"}
GET = {"/", "/healthz", "/v1/status", "/v1/verify", "/v1/runtime"}
API_KEY = os.environ.get("JX_API_KEY", "").encode()
VM_KEY = os.environ.get("JX_API_TOKEN", "").encode()
NATIVE = ct.CDLL(str(ROOT / "native.so"))
NATIVE.vm_call.argtypes = [ct.c_char_p] * 3 + [ct.c_int, ct.c_void_p, ct.c_size_t]
NATIVE.vm_call.restype = ct.c_int
NATIVE.codec_call.argtypes = [ct.c_int, ct.c_char_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
NATIVE.codec_call.restype = ct.c_int

# A fixed program check must succeed in this process before HTTP readiness.
RESULT = json.loads(subprocess.check_output([str(ROOT / "integrated")], timeout=45, env={}))
RESULT["commit"] = os.getenv("RENDER_GIT_COMMIT", "local")
RESULT["scope"] = "fixed program at startup"
print("JXCLOUD BOOT PASS", json.dumps(RESULT), flush=True)


def vm(method, path, obj, authorized):
    output = ct.create_string_buffer(4096)
    body = json.dumps(obj, separators=(",", ":")).encode()
    status = NATIVE.vm_call(method.encode(), path.encode(), body,
                            int(authorized), output, len(output))
    if status == 500:
        return 500, {"error": "native_call_failed"}
    return status, json.loads(output.value)


def transform(decode, data):
    out = ct.create_string_buffer(PLAIN if decode else ARCHIVE)
    n = NATIVE.codec_call(int(decode), data, len(data), out, len(out))
    if n < 0:
        return -n, {"error": "codec_rejected"}
    return 200, out.raw[:n]


def unique(pairs):
    mapping = dict(pairs)
    if len(mapping) != len(pairs):
        raise ValueError("duplicate field")
    return mapping


def coordinates(method, query, data, write):
    if method == "GET":
        fields = unique(parse_qsl(query.decode("ascii"), strict_parsing=True,
                                  max_num_fields=3, keep_blank_values=True))
        if not all(re.fullmatch(r"[0-9]{1,10}", v) for v in fields.values()):
            raise ValueError("bad query")
        fields = {key: int(value) for key, value in fields.items()}
    else:
        fields = json.loads(data, object_pairs_hook=unique)
    need = {"x", "y", "z", "value"} if write else {"x", "y", "z"}
    if type(fields) is not dict or set(fields) != need:
        raise ValueError("bad shape")
    for key, value in fields.items():
        if type(value) is not int or not (0 <= value <= (255 if key == "value" else 0xffffffff)):
            raise ValueError("out of bounds")
    return fields


class Budget:
    """Instance-wide authenticated codec quota: 8 immediate, 2 per second refill."""
    def __init__(self):
        self.tokens = 8
        self.last = time.monotonic()
        self.active = 0

    def take(self):
        now = time.monotonic()
        self.tokens = min(8, self.tokens + (now-self.last)*2)
        self.last = now
        if self.active >= 2 or self.tokens < 1:
            return False
        self.tokens -= 1
        self.active += 1
        return True


budget = Budget()


async def read_exact(receive, length):
    data = bytearray()
    while True:
        event = await receive()
        if event["type"] != "http.request":
            raise ValueError("disconnect")
        data.extend(event.get("body", b""))
        if len(data) > length:
            raise ValueError("too long")
        if not event.get("more_body"):
            if len(data) != length:
                raise ValueError("short body")
            return bytes(data)


async def route(scope, receive):
    method = scope["method"]
    path = scope["path"]
    if path in GET:
        if method != "GET":
            return 405, {"error": "method"}
        if path == "/":
            return 200, {"engine": "JARVIS-X Omega3", "health": "/healthz",
                         "vm": "/v1/status", "verification": "/v1/runtime",
                         "bearer_post": sorted(CODEC)}
        if path == "/v1/runtime":
            return 200, RESULT
        if path == "/healthz":
            if len(API_KEY) < 32:
                return 503, {"status": "configuration_required"}
            return vm("GET", path, {}, False)
        return await asyncio.to_thread(vm, method, path, {}, False)
    if path not in CODEC | WRITES | {"/v1/read"}:
        return 404, {"error": "not_found"}
    if method != "POST" and not (method == "GET" and path == "/v1/read"):
        return 405, {"error": "method"}

    def values(key):
        return [v for k, v in scope["headers"] if k.lower() == key]

    if path in CODEC:
        auth = values(b"authorization")
        if len(API_KEY) < 32 or len(auth) != 1 or not hmac.compare_digest(auth[0], b"Bearer "+API_KEY):
            return 401, {"error": "unauthorized"}
    if path in WRITES or (path == "/v1/read" and VM_KEY):
        auth = values(b"x-jx-token")
        if len(VM_KEY) < 24 or len(auth) != 1 or not hmac.compare_digest(auth[0], VM_KEY):
            return 403, {"error": "vm_auth_required"}

    sizes = values(b"content-length")
    if values(b"transfer-encoding") or len(sizes) > 1:
        return 400, {"error": "framing"}
    if not sizes and path in CODEC:
        return 411, {"error": "length_required"}
    if sizes and not re.fullmatch(rb"[0-9]{1,10}", sizes[0]):
        return 400, {"error": "length"}
    n = int(sizes[0]) if sizes else 0
    limit = ARCHIVE if path == "/v1/decode" else PLAIN if path == "/v1/encode" else 1024
    if n > limit:
        return 413, {"error": "size"}
    if path in CODEC:
        if not budget.take():
            return 429, {"error": "quota"}
        try:
            data = await asyncio.wait_for(read_exact(receive, n), 10)
            return await asyncio.to_thread(transform, path == "/v1/decode", data)
        finally:
            budget.active -= 1

    data = await asyncio.wait_for(read_exact(receive, n), 5)
    obj = {}
    if path in {"/v1/read", "/v1/write"}:
        obj = coordinates(method, scope.get("query_string", b""), data, path == "/v1/write")
    return await asyncio.to_thread(vm, method, path, obj, path in WRITES)


async def app(scope, receive, send):
    if scope["type"] != "http":
        raise RuntimeError("HTTP only")
    try:
        status, obj = await route(scope, receive)
    except asyncio.TimeoutError:
        status, obj = 408, {"error": "timeout"}
    except (ValueError, RecursionError):
        status, obj = 400, {"error": "invalid_request"}
    except Exception:
        status, obj = 500, {"error": "internal_error"}
    headers = [(b"cache-control", b"no-store"), (b"x-content-type-options", b"nosniff")]
    if isinstance(obj, bytes):
        body = obj
        headers += [(b"content-type", b"application/octet-stream"),
                    (b"x-jx-sha256", hashlib.sha256(body).hexdigest().encode())]
    else:
        body = json.dumps(obj, separators=(",", ":")).encode()
        headers.append((b"content-type", b"application/json"))
    if status == 401:
        headers.append((b"www-authenticate", b"Bearer"))
    if status == 429:
        headers.append((b"retry-after", b"1"))
    headers.append((b"content-length", str(len(body)).encode()))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


if __name__ == "__main__":
    import uvicorn
    import probe
    if len(API_KEY) < 32:
        raise SystemExit("Configure JX_API_KEY before starting")
    port = int(os.getenv("PORT", "10000"))
    if not 1 <= port <= 65535:
        raise SystemExit("Invalid port")
    probe.start(RESULT["commit"])
    uvicorn.run(app, host="0.0.0.0", port=port, workers=1, http="h11", ws="none",
                lifespan="off", access_log=False, proxy_headers=False,
                limit_concurrency=32, timeout_keep_alive=4, server_header=False)
