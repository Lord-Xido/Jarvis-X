# JARVIS-X Ω³ Cloud VM

The service runs the native C++17 Morton96 VM, a fixed program check and the JX3D0002 codec in one container. The Docker build and final image use Debian Bookworm so the compiled code loads with the shipped libstdc++. CI tests the final image as UID 65534 with a read-only filesystem and 512 MiB memory limit.

## Check a deployment

- [Health](https://jarvis-x-omega3-cloud-vm.onrender.com/healthz) returns `status=ok` after the program check succeeds and the API key is configured.
- [Runtime](https://jarvis-x-omega3-cloud-vm.onrender.com/v1/runtime) shows the running revision, digest, final register, corruption test and 3D verification results from startup. Reading this endpoint does not trigger execution.
- [Status](https://jarvis-x-omega3-cloud-vm.onrender.com/v1/status) shows current volatile VM counters. [Verify](https://jarvis-x-omega3-cloud-vm.onrender.com/v1/verify) checks address reversibility for allocated pages.

The private environment settings belong on the Cloud VM service. Use independent high-entropy secrets for the codec (`JX_API_KEY`, at least 32 bytes) and VM (`JX_API_TOKEN`, at least 24 bytes). Never put the values in Git, links or logs. Use HTTPS. With no VM token configured, VM mutations are disabled and empty VM reads are public.

## Encode and recover a file

Set the local environment variable `JX_API_KEY` from the Cloud VM's private environment. The following Python 3 example takes a local `input.bin` and checks byte equality and both response digests. The client connects only to the expected host.

```python
from hashlib import sha256
from http.client import HTTPSConnection
from pathlib import Path
import os

def call(operation, data):
    c = HTTPSConnection("jarvis-x-omega3-cloud-vm.onrender.com", timeout=90)
    try:
        c.request("POST", "/v1/" + operation, data, {
            "Authorization": "Bearer " + os.environ["JX_API_KEY"],
            "Content-Type": "application/octet-stream",
        })
        r = c.getresponse()
        out = r.read()
        if r.status != 200 or sha256(out).hexdigest() != r.getheader("X-JX-SHA256"):
            raise RuntimeError((operation, r.status))
        return out
    finally:
        c.close()

source = Path("input.bin").read_bytes()
archive = call("encode", source)
recovered = call("decode", archive)
if recovered != source:
    raise RuntimeError("reconstruction mismatch")
print("PASS", len(source), len(archive), sha256(recovered).hexdigest())
```

- POST `/v1/encode` accepts up to 1,048,576 raw bytes. POST `/v1/decode` accepts up to 1,052,672 archive bytes and enforces the same raw limit. The extra space covers zlib expansion and block headers.
- Send a single Content-Length. The responses are binary. Errors include 401 for missing or invalid credentials, 413 for excessive request size, 422 for an invalid archive and 429 for the per-process quota. The codec allows two simultaneous calls, a burst of eight and a refill of two per second.
- JX3D0002 uses 64 KiB zlib blocks, position checks, and SHA-256. This format does not encrypt payloads or authenticate the author.

## Sparse VM

With the VM token configured, send `X-JX-Token` on every read and mutation. GET `/v1/read?x=1&y=2&z=3` returns a byte. POST `/v1/write` accepts JSON such as `{"x":1,"y":2,"z":3,"value":42}`. Each axis is an unsigned 32-bit coordinate. POST `/v1/commit` takes a snapshot and POST `/v1/rollback` restores the most recent snapshot. All callers share one VM. Restarting clears memory and the snapshot. At most 1,024 pages of 4 KiB each are allocated in the active state.

## Build and verification

Run from the repository root.

```sh
docker build -f runtime/jxcloud/Dockerfile -t jxcloud:test .
docker run --rm jxcloud:test /opt/jxcloud --selftest
```

See [the CI workflow](../../.github/workflows/jxcloud.yml) for disposable local HTTP tests. Use an isolated VM because these tests write and roll back data.

1. `generate.py` reproduces the 1,000,033-line source from the production candidate and checks the pinned SHA-256 before extracting the fixed program. One million lines hold 32-bit instructions.
2. `integrated.cpp` encodes 4,000,000 bytes, decodes 62 blocks, checks equality, runs the decoded words and rejects a damaged archive. `oracle.py` independently parses and interprets the source at build time. The expected 64-bit result is `10469318036826752937`.
3. Two implementations compare sparse neighbor updates on a periodic 1,000³ grid. The fault run commits 11 updates and rejects one. A separate run crosses all three boundaries. These tests visit active cells only.
4. The fixed C++ checks repeat before HTTP startup. User uploads are data only. The API does not execute submitted code.
5. Optional `JX_PROBE_REVISION` must equal the full deployed Git SHA. On startup the probe checks the configured public hostname and waits for that revision. It tests HTTPS codec reconstruction with synthetic bytes, negative requests and a read-only VM access check if configured. Inspect Render logs for `HTTPS PROBE PASS`. Clear the setting or use `off` to skip on subsequent deployments.
