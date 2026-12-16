# Omega3 hypervolume FP32 ANN codec (research reference)

Standalone C++17 reference for a virtual torus with side L=1000^1000=10^3000 and 10^9000 logical positions. Coordinates are 9966 bits per axis, 29898 bits packed Cartesian. No dense allocation or claim of physical execution of this domain.

## Operation
- Arbitrary precision base-1000 folding and inverse; modular map (x+y,y+z,x+y+z), determinant 1.
- 64-byte canonical ROM, eight 64-bit instructions: INIT, FADD8, ANN_ENCODE, ANN_DECODE, CHECK, COMMIT, LOOP, HALT.
- Eight correlated positive quarter-grid FP32 lanes; independent integer reference q(k)=q(0)+11k.
- Fixed encoder z=(q0,q1-q0), least-squares trained linear decoder 8->2->8, residual r=q-Wz. Sparse codec stores mode byte, two little-endian int32 latents, mask byte, and int32 residuals.
- Compare raw, dense and sparse modes; optimizer is payload-size-first, with timing tie-break. No promise of speedup. Candidate state commits only after numerical and metadata checks.

## Reproduce
Requires GCC or Clang, C++17, Boost multiprecision headers, Python 3 and Bash. Run from any directory:
```sh
bash cpp_runtime/omega3_hypervolume_fp32_ann/verify.sh
```
Or compile manually with -O3 -fno-fast-math -ffp-contract=off and pass the supplied ROM path.

## Local results
Fresh run: 1,000,000 forward additions, 750,250 VM instructions, 125,000 verified transactions, 128 full-width address round trips, 246 rejected injected corruptions, early HALT rejected. Selected sparse mode payload 1,282,000 bytes versus raw 4,125,000; about 68.92% reduction, excluding metadata, allocation and model costs. Timings depend on environment; historical report is not a performance guarantee.

## Boundaries and next steps
This is an isolated reference, not wired into the main runtime. Full-width geometry is verified separately from the 10^10-per-axis active transaction addressing. ANN is a fixed encoder and fitted linear decoder on synthetic correlated data, not a 3D CNN or general intelligence. Arithmetic is bounded, not full IEEE 754; signed latent/residual arithmetic needs checked widening before accepting arbitrary inputs. Packet integrity is semantic, not cryptographic authentication. Fault tests are selected injections, not exhaustive security verification. No persistent recovery, GPU, distributed scheduling or physical 10^9000 iteration execution. Integrate arbitrary-width tile identifiers with the active scheduler before claiming end-to-end hypervolume addressing.

Source SHA-256: 5a93fae9faebf27146318a64ef77c09aba7eaac5f2f20d9c05e991902ff5c186
ROM SHA-256: 3589f596ccbfdcd09c27b6bd22c48eb617d4d475c305e519a50bab2922ab0a63
