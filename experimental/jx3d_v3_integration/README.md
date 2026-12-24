# JARVIS-X Ω³ v3 integration — Issue #582

This branch is an **integration scaffold**, not a completed v3 source port.

## Intended runtime
C++17; OpenSSL SHA-256; 32³ reversible Morton blocks; adaptive RAW/RLE/modular-delta+RLE; exact candidate precommit reconstruction; pack/verify/unpack; legacy v1/v2 reading.

## Source provenance
The v3 source was generated as a ChatGPT conversation artifact (`jarvis_x_omega3_unified_v3.cpp`) and has **not** been transferred to this repository. Do not merge this branch until the complete source is added and the CI checks pass.

## Build after source is committed
```sh
cmake -S experimental/jx3d_v3_integration -B build/jx3d_v3
cmake --build build/jx3d_v3 --parallel 2
ctest --test-dir build/jx3d_v3 --output-on-failure
```

## Required validation
1. Exact roundtrip: zero, ramp, random, empty, 32³ boundary and partial blocks.
2. Separate-process SHA-256 comparison against originals.
3. Corruption, truncation, malformed RLE, traversal, symlink and duplicate-name tests.
4. Address decompression-bomb limits and atomic extraction.
5. Benchmark against RAW, zstd and existing JX3D codec; avoid unsupported performance claims.

## Scope limits
Byte-container storage is not trained ANN inference or native media semantics. SHA-256 stored inside an unauthenticated archive does not establish authenticity.
