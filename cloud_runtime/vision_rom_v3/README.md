# JARVIS-X Ω³ Cloud Vision-ROM v3.0 — Verified Bytecode

A runnable single-node, cloud-ready reference implementation evolved from the supplied C++17 Vision-ROM quine. It is not deployed on a cloud account. The native shared library implements reversible zero-boundary XOR on arbitrary bounded 3D byte tiles. The original quine is included unchanged and remains separately executable; it does not replicate the Python service or deploy itself.

## Repository integration

This isolated module preserves the v3 native codec, quine, browser UI and cloud service. The original local experiment's receipts are in `receipts/`; they are historical evidence, not GitHub CI results. The original PDF is not checked in. Generate a synthetic 16:9 test fixture with `python make_fixture.py` after installing requirements, or supply the original PDF under `JARVIS-X_80K_virtual_frame.pdf`. The synthetic fixture differs from the original; hashes and compression ratios will differ. Do not overwrite the original PDF with the fixture generator. Tests write new receipts at the module root.

## Run with Docker Compose

Requires Docker with Compose. Generate a fresh encryption key and access token (do not commit or share these values):

```sh
python3 -c 'import secrets; print("JX_KEY="+secrets.token_hex(32)); print("JX_TOKEN="+secrets.token_urlsafe(32))' > .env
chmod 600 .env
docker compose up --build
```

Open http://127.0.0.1:8000 and enter JX_TOKEN from .env. Upload a 16:9 PDF (or the generated fixture) and choose PDF as modality; select a pixel coordinate and render its containing tile. Other supported modalities: image, audio, video, text, binary. Preserve the encryption key and back up the named Docker volume together; changing or losing the key makes prior jobs unreadable. Do not run `docker compose down -v` unless you intend to erase data.

## Native Linux build

Install g++, make, pkg-config, libpoppler-cpp-dev, libpoppler-dev, libssl-dev, zlib1g-dev, ffmpeg, Python and a venv. From this directory:

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
make -j2
python make_fixture.py
python test_vm.py
python test_runtime.py
export JX_KEY=$(python -c 'import secrets; print(secrets.token_hex(32))')
export JX_TOKEN=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')
# Save both values privately before starting persistent storage.
uvicorn app:app --host 127.0.0.1 --port 8000 --limit-concurrency 12
```

## API (Bearer authorization required except health and UI)

```sh
curl -H "Authorization: Bearer $JX_TOKEN" --data-binary @JARVIS-X_80K_virtual_frame.pdf 'http://127.0.0.1:8000/jobs?modality=pdf&name=frame.pdf'
# Replace JOB with returned UUID.
curl -H "Authorization: Bearer $JX_TOKEN" http://127.0.0.1:8000/jobs/JOB/restore -o restored.pdf
cmp restored.pdf JARVIS-X_80K_virtual_frame.pdf
curl -H "Authorization: Bearer $JX_TOKEN" http://127.0.0.1:8000/jobs/JOB/tile/39/21 -o tile.png
```

`GET /jobs/{job}` returns the verified manifest; `/preview` returns the reconstructed PNG preview; `/address?x=40000&y=22500&c=0&b=0` maps an individual pixel bit. Virtual tile endpoints render the first 16:9 PDF page on demand using PyMuPDF and perform a native reversible codec round trip. Those requested virtual tiles are not cached as encrypted objects; the original PDF and its low-resolution preview are encrypted at rest. Image, PDF and text visual previews and sampled video frame/audio waveform are separate derived representations, not lossless transcodes of the source. Original bytes are preserved for all six modalities. Source upload cap: 32 MiB; no full 80K raster allocation.

## Computational model

Logical torus: N=10^12 per axis, 10^36 byte positions, 120-bit Morton addresses. The runtime stores allocated source blocks only. Each job has its own coordinate namespace; sequential source blocks have coordinates (i,0,0), a visual preview has (0,0,1). 32^3 byte source blocks use zero padding with authenticated original length. The visual geometry is (4,w,h) with RGBA fastest. Each block tests RAW, zlib, XOR3D+zlib and selects smallest payload. D(E(B))=B. AES-256-GCM is applied with random 96-bit nonces, per-job HKDF-derived keys, authenticated metadata; the manifest is separately encrypted under the master key. Nonce uniqueness is probabilistic with random generation, not formally guaranteed. Manifest publication uses an atomic rename after verifying all original blocks; interrupted uploads can leave uncommitted orphan directories, and power-loss durability is not guaranteed. Each job manifest contains a SHA-256 digest of canonical object descriptors (not a Merkle tree). The master key and access token are separate.

## Verification and deployment boundary

`receipts/verification.json` is the historical receipt from actual local C++ and FastAPI TestClient execution. Docker configuration is supplied but the image has not been built/tested in this environment. Single service, local filesystem encrypted object store, bounded per-job thread pool, two active processing slots. The service is not a distributed scheduler, a multi-tenant service, a trained ANN, or a physical 10^36-byte machine. Full 3.6-billion-pixel scan was not run; individual tile queries were tested at origin, center and boundary. No guarantee of equivalent pixel rendering between Poppler and PyMuPDF. Automatic optimization includes candidate codec selection and exact signed-exponent XOR stage selection. No autonomous source-code mutation or ANN training was executed.

For a private cloud VM, use Compose with a persistent encrypted disk and configure a TLS reverse proxy or VPN. Do not expose the current service directly to the public Internet. Production requirements include tenant isolation and authorization, secret manager/KMS, audit and quota enforcement, worker isolation and sandboxing of untrusted PDF/image/FFmpeg parsing, backups and object storage, monitoring, durable queue, key rotation and controlled load testing. Audio/video decoding uses temporary plaintext input files; use protected tmpfs or encrypted scratch storage. Upload/restore buffers and decoded pixels exist in RAM. Do not use the reference system for sensitive patient or production data without these controls and review. This service has not undergone a security audit.

## Quine

```sh
./vision_quine selftest
./vision_quine > replica.cpp
cmp vision_quine.cpp replica.cpp
```

## v3 fixed-program bytecode and iteration geometry

The native library dispatches a fixed 64-bit word program, with OP[63:56], FLAGS[55:48], DST[47:32], SRC[31:16], IMM[15:0]. Registers 0–2 are byte tiles; source 0 is immutable. Program: ENC3D 1,0; DEC3D 2,1; VERIFY 2,0; COMMIT 1,0; HALT. Inverse mode swaps ENC3D/DEC3D. Iteration count is a bounded uint64 execution-context parameter. The fixed program verifies the inverse result before publishing the candidate; invalid arguments leave the caller buffer unchanged. The VM does not accept arbitrary external bytecode or implement the previously proposed full ISA.

The iteration cube is [0,1000000)^3, linear index i+1000000*j+1000000000000*k; T=10^18 steps denotes the state after the last step. On a finite tile with zero-boundary commuting shifts, E=prod_a(I+S_a), E^P=I for P=next power of two >= largest axis. For each T the engine reduces modulo P, chooses equivalent positive or negative exponent with fewer bytewise XOR operations, then composes dyadic shift stages. Inverse dyadic shifts use forward cumulative XOR. T=10^18 is divisible by 2^18; on the tested <=1024-axis tiles it is identity. T-1 is nontrivial on nonconstant samples. This is exact for the fixed linear tile operator, not for nonlinear ANN, I/O, encryption or general VM programs. The 10^18 states were not individually evaluated or stored. `test_vm.py` physically runs one million complete encode/decode cycles on an eight-byte tile, and tests reference equivalence on six shapes. `receipts/vm_verification.json` and `receipts/verification.json` contain the original local results; rerunning tests generates new results in the module root.

Authenticated endpoint: `GET /jobs/{job}/tile/{tx}/{ty}/power?steps=999999999999999999`. Returns transformed PNG and X-JX-Receipt with decimal-string iteration count, exact inverse check, SHA-256 digests and native dispatch counters. It is an ephemeral visual transformation; it does not modify the committed job or encrypt the output tile. Browser UI supports the same endpoint. No browser automation test, Docker build, remote deployment or distributed benchmark was performed. The original quine remains a separate unchanged program.
