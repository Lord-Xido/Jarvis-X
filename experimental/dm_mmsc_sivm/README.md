# Dr Moagi Multimodal Multimedia Cloud Computing Synthetic Intelligence Virtual Machine (DM-MMSC-SIVM), prototype v0.1

Integrated C++17 research VM, based on the prior JARVIS-X recursive affine engine, adaptive navigation ANN, and 80K procedural panel. This is a local, network-accessible prototype, not a deployed cloud service or a general-purpose AI system.

## Build and reproduce (Linux)
Requires g++, OpenSSL development headers/libcrypto, Python 3, Pillow (verification GIF only), DejaVu Sans fonts for GIF labels.

```
./build.sh
python3 verify.py
```

The verification script creates demo inputs and runs serial and four-worker jobs, compares complete state and trace bytes, compiles the 16 generated C++ functions and checks one reference vector per function, starts a loopback HTTP gateway, tests concurrent isolated jobs, input perturbations and rejection of malformed RGB, and creates GIF/PNG previews one directory above the source. It terminates the local service on completion. Test port 18765 must be free.

Run a single local job (outputs written to current directory):

```
cd demo
../vm input.txt rgb.raw pcm.raw 20261215 16 4
```

Inputs: UTF-8 text bytes (up to 65536), raw RGB8 exactly 32x32x3, mono little-endian signed PCM16 at 16 kHz (1–16000 samples). Text is byte-feature input, not language understanding. RGB and PCM are simple statistical features and full input digests, not semantic vision or speech recognition. The sample inputs are synthetic. Outputs: panel.ppm (320x240 overview), tile.ppm (256x256 native-resolution subregion), output.wav (0.1 s per accepted epoch), result.json, trace.jsonl, state.3d (Morton grid and ANN tile), generated_kernel.hpp, kernel_tests.cpp, individual accepted frames. Pixel coordinates are sampled directly from an 80000x80000 virtual panel. The entire panel is not rendered. The logical 10^18 voxel coordinate domain is distinct from the materialised periodic 32^3 lattice.

## Local API
```
python3 service.py
```
GET /health, POST /run, default 127.0.0.1:8765. JSON fields `text`, `rgb_b64`, `pcm_b64`, `seed` (unsigned 64-bit), `steps` (2–32), `workers` (1–4). Returns result, epoch trace, and base64 PPM/WAV artifacts. Two simultaneous jobs maximum; each uses a separate process and temporary directory. No durable session persistence across requests, authentication, TLS, multi-host orchestration, or external exposure tested. Do not expose directly to the public Internet.

## Semantics
For each epoch: feature/digest input plus previous committed media digest -> recursively expanded affine bytecode -> exact symbolic normalisation mod 2^32 -> disjoint tiled parallel grid evaluation -> independent reference interpreter -> adaptive ANN update -> 3D ray-traced visual and deterministic audio synthesis -> serial media comparison -> reversible spatial encoding, decoding, full byte comparison and SHA-256 -> atomic in-process commit or rollback. Generated C++ bank is emitted at end and compiled/tested separately by verify.py; the live path executes the fused affine operator rather than invoking a compiler each epoch. State includes ANN weights, PRNG, grid, source input digest, feedback digest and render phase. Feedback is digest-driven, not semantic self-reflection; the ANN is a 6-8-4 online imitation controller, not a trained multimodal foundation model. The VM does not rewrite its own unrestricted executable or learn the affine optimisation rules. No claim of formal correctness for all workloads, cryptographic authentication, 8K real-time performance, or 10 MB total deployment footprint. SHA-256 is integrity checking, not encryption or authentication. Dynamic libraries, Python service and OS are excluded from the compiled core size.

`receipt.json` records this run. Linux binary is included for convenience; rebuild for your target platform. `demo/` holds representative inputs, state, outputs, trace and generated C++ tests. The output WAV is a short synthetic waveform, not speech or music generation.
