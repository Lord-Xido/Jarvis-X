# JARVIS-X Omega3 dual-scale permeation ANN (experimental)

User-originated geometric ANN prototype by Dr Matladi Maxwell Moagi; AI-assisted exact memoization and address optimization. Standalone C++17 research benchmark, not a replacement for the native tile codec or swarm.

## Build and test

```sh
cmake -S cpp_runtime/dual_scale_ann -B build/dual_scale_ann -DCMAKE_BUILD_TYPE=Release
cmake --build build/dual_scale_ann --parallel
ctest --test-dir build/dual_scale_ann --output-on-failure
./build/dual_scale_ann/jarvisx-dual-scale-ann
```

The executable compares all one million output classes, checksums and nonzero-neighbor counts between reference and optimized implementations, plus one million inverse address round trips. A failure throws and yields nonzero exit status.

## Architecture

- Shared deterministic, untrained FP32 network: 256 x 16 embedding, 16 x 64 projection, 4 x 4 x 4 toroidal six-neighbor diffusion with alpha=1/8, ReLU, 64 x 32 decoder and argmax.
- 1000^3 logical toroidal macro lattice; prior output classes provide scalar energy in [0,1]. A global recurrent token also feeds the next input.
- Affine single-visit traversal p=(387420489*t+654435761) mod 10^9, inverse multiplier 513180409. Raster traversal is a separate workload, not an equivalent ordering.
- Inverse addressing reconstructs a prior voxel's energy from its stored class and visitation index. Valid for this single-pass traversal only.
- Certified zero-field LUT: for each stride s=1,1000,1000000, consider both ordinary and wrap edges d=s and d=-999*s. The cyclic temporal gap is min((d*INV mod TOTAL), TOTAL-(d*INV mod TOTAL)). The minima by axis are 332771409, 180409000 and 409000000. Thus no previously visited spatial neighbor exists in a prefix of at most 180409000 steps. The 256-entry lookup is only valid within this certified interval and with fixed weights.
- Raster exact memoization keys on token ID and FP32 neighbor-energy bit pattern. No further quantization. Cache must be invalidated if parameters or numerical execution semantics change.
- Micro diffusion weights are center 1/4 and each of six neighbors 1/8. This is convex averaging in exact arithmetic; no claim of stability of the complete argmax recurrence.

## Local verification, 2026-12-11

GCC C++17, -O3 -ffp-contract=off, one run. Permuted reference 1.821874 s, cached 0.005668 s (~176.42M transitions/s); raster reference 1.388254 s, cached 0.066961 s (~14.93M transitions/s). Both modes matched their own references exactly; raster nonzero-neighbor count 999999 and cache misses 19253. Checksums 7cd5f8f5a8c5d631 and 3d615f2eb2763f6b respectively. Timing is workload- and hardware-specific, not a CI acceptance criterion. Checksums are noncryptographic diagnostics. Exact output comparison is within a single build; cross-platform bitwise identity is not established.

## Limits

One million steps per run; one billion addressable positions, not densely materialized. The 64-neuron state is scratch, not independent persistent state at every coordinate. No trained LLM, GPU, distributed execution, autonomous learning, full 10^18 iteration execution or production deployment. The 1000000^3 extension needs wider addresses and overflow-safe modular arithmetic; arbitrary recurrent sequences cannot generally be skipped. This benchmark retains the tested fixed-size implementation and does not implement a general automatic optimizer. Cached transitions are not fresh neural evaluations.
