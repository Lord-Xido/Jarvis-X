# JARVIS-X Ω³ — Native 3D Inward Verification Engine v3.0

Canonical research baseline designated by Dr. Matladi Maxwell Moagi on 2026-12-15.

## Build and execute

Linux reference environment, C++17, Boost headers, zlib and OpenSSL libcrypto.

```sh
g++ -std=c++17 -O2 native_asset.cpp -lz -lcrypto -o native_inward.bin
./native_inward.bin --legacy-selftest
mkdir -p run
(cd run && ../native_inward.bin > verification.txt)
python3 -m pip install pillow trimesh numpy
(cd run && python3 ../independent_verify.py)
```

Run only in a dedicated writable directory: existing output files are overwritten. Generated artifacts are not checked in. To rerun the generated ROM: `../native_inward.bin --run fighter_native.bin` (from the run directory).

## Canonical architecture

- Sparse torus (Z/10^12000 Z)^3: 10^36000 logical positions, 39,864 bits per axis, 119,592-bit Morton keys, zero-default 64-bit words, eight 64-bit registers.
- Fixed 10-byte little-endian bytecode: OP8, A8, IMM64. Opcodes 00–0F: LI, ADD, XOR, MOVE_POS, MOVE_NEG, STORE, LOAD, HALT, REFINE, CENTER, RADII, SURFACE, TEXTURE, GLB, RENDER, VERIFY.
- Native C++ superellipsoid synthesis, deterministic 8192×8192 grayscale texture, PNG/zlib, GLB/glTF 2.0, depth-buffered CPU renderer.
- JXA3 live-state codec includes core, geometric arrays and multimedia payloads; ROM and undo history remain separate.
- CTR: execute candidate, repeat with same interpreter, encode/decode, compare, commit; restore prior snapshots and replay all checkpoints. SHA-256 provides integrity comparison, not authentication.
- Fixed-point refinement: q' = q* + trunc((q-q*)/2). For the embedded ROM, maximum initial error 447; nine sweeps reach the fixed point. The symbolic 10^9000 iteration count applies only to this recurrence, not arbitrary physical computation.

## Reference run (previously recorded locally; not GitHub CI)

240 instructions / 2,400-byte ROM; 240 state round trips; 480 reverse/replay checkpoint matches; 45 components, 96,525 vertices, 178,560 triangles; 180 independently compared mesh arrays; 67,108,864 exact grayscale texels; 82,917,244-byte JXA3; 7,274,196-byte GLB. Ten injected faults rejected. Reported native execution: 15.8802 s on the local reference environment.

Reference final-state SHA-256: 3a6a994d46ea79361a6792c9a3e3b701eb9972c2ff90a298cbe56832f28f288a.
Source SHA-256:
- native_asset.cpp: f330cdbd49ad3a6f43cc32bf571f3fac3df5faa228c9dcc49d5fabe57ab12eb3
- legacy_vm.cpp: 7d866e250b06ebfae41e32d9bf4c12e1ad21270ac40ac70442714682ca2af1e4

## Boundaries

Symbolic addresses do not imply physical memory or processing throughput. Journal restoration is not inversion of geometry or rasterization. Same-interpreter replay may miss common-mode errors; independent parsing tests structure and payloads, not all semantics. Floating-point and compression output may vary across platforms. No trained ANN, autonomous self-modification, real-time GPU rendering, photorealism, cryptographic authentication or exhaustive formal verification is claimed. Future optimizations must preserve the canonical semantics and distinguish demonstrated features from proposals.
