# JARVIS-X Ω³ recursive geometric ANN firmware v3.0

Bounded native C++17 research runtime. This is an opt-in reference, not hardware boot firmware or a production replacement.

## Geometry and invariants

Ten functional layers per recursive level; 2^3 spatial children per layer; depth two gives (10*8)^2 = 6400 leaf bits. The implementation packs these into 100 words, each with 4^3 Morton positions. Each step updates all binary positions; only one rotating 64-voxel tile undergoes the continuous geometric pipeline. The ANN is a deterministic 16→12→6 integer MLP (282 shared parameters) with a 256-entry exhaustively checked feature LUT; inference is block-level, not independently instantiated at each voxel.

The geometric path uses fixed seven-point convolution, periodic advection–diffusion, a conformally projected Ricci-inspired finite difference step, separable Gaussian coupling, neighboring memory, normalization, skip reconstruction and a three-threshold search. The binary path uses hierarchical XOR folding, RAW/SPARSE/FOLDED-SPARSE packet selection, exact decode and second-order XOR evolution:
B[t+1] = B[t-1] XOR F(B[t],t).
The same deterministic operator recovers B[t-1] from B[t+1] and B[t]. The source tests 384 directional basis mappings, all 256 ANN signatures, 1000 random codec round trips, structured inputs, source blocks, candidate state reconstruction, fault detection and full temporal reversal.

## Build and verify

From repository root (GNU or Clang):
```sh
cmake -S cpp_runtime -B build-omega3 -DCMAKE_BUILD_TYPE=Release -DJARVISX_BUILD_OMEGA3_RECURSIVE_FIRMWARE=ON -DJARVISX_BUILD_GL_VISUALIZER=OFF
cmake --build build-omega3 --target jarvisx-omega3-recursive-firmware -j
ctest --test-dir build-omega3 -R '^omega3-recursive-firmware-' --output-on-failure
```

Standalone reproduction from this directory:
```sh
g++ -O3 -march=native -std=c++17 jarvis_omega_opt.cpp -o /tmp/jarvis-omega3
/tmp/jarvis-omega3 1000000 jarvis_omega_opt.cpp
```
The runtime writes jarvis_omega_trace.csv in the working directory; tests use separate build directories. Do not use fast-math if comparing numeric results. The process exits nonzero on failed invariants.

## Prior local experiment (2026-12-02)

See receipt.txt for the original local execution output; timings are machine dependent, not GitHub CI results. The reference reported 1,000,000 forward and reverse iterations, 6.4 billion logical bit-position updates, 64 million continuous voxel updates, 10 rejected synthetic faults, zero historical journal bytes, and final FNV-1a 935fab4c2d984cea. Residual Hamming weight fell from 3,556,309 to 2,809,175 using input-aware threshold selection; this is not a compression ratio or learned generalization. All dynamic packets were RAW (801 bytes). Source and receipt hashes match the original local artifacts. The complete trace is reproducible; the original trace SHA-256 is ddc106cffec3f6a93c6cb2d92d87a49d0a7012f7e9e0bd7c3ac5038eab64df92 (not committed).

## Limitations

No trained ANN, arbitrary-depth sparse addressing, cryptographic runtime journal, general tensor Ricci solver, general multimodal codec, autonomous self-modification or astronomical execution. The local fault test flips a staged bit and checks the inverse relation; it is not a comprehensive adversarial integrity test. FNV-1a is not cryptographic. Exact reversal is for the binary pair with fixed parameters and deterministic replay on the tested environment; floating point differences across platforms may alter trajectories. The symbolic domain 10^6000000 is not allocated or executed. Full runtime CI and broader integration remain review gates.
