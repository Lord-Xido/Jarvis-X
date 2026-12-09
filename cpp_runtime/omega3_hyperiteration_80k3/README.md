# JARVIS-X Ω³ — Recursive 80K³ hyper-iteration engine v0.2

Technical reference, 9 December 2026. Refines the v0.1 supplied image-based runtime. C++17, Boost.Multiprecision, libpng, OpenSSL libcrypto. No network access, no trained model. The original source illustration is not included in this public integration. Generate the synthetic fixture below, or supply your own PNG.

## Build and reproduce

```sh
python3 make_fixture.py source.png
g++ -O3 -std=c++17 optimized.cpp -o optimized -lpng -lcrypto
./optimized source.png test
./optimized source.png bench 40 100
H=$(python3 -c 'print(10**54)')
./optimized source.png run 40 "$H" 1000 horizon.bin projection.png
./optimized source.png verify horizon.bin
./optimized source.png query horizon.bin 40000 40000 40000
```

`recursive.cpp` is the original scalar reference with its CLI entry point renamed to `original_main` to permit inclusion. `virtual80k.cpp` is unchanged. `optimized.cpp` is the new entry point. On Debian-like systems install g++, libboost-dev, libpng-dev, libssl-dev. The generated binary certificate is data, not a native executable. Compile on the target platform. The generated PNG projection is the occupancy-weighted 40×40 image of the computed lattice, not an 80K render.

## Mathematical contract

Logical torus N=80,000 on each axis, address x+Ny+N²z, 512 trillion logical voxels. Actual sampled lattice side L divides N and is between 2 and 80 inclusive. The physical lattice stores L³ bits as byte values, plus target and neighbour indices. It is periodic on the sampled grid, with stride N/L; unsampled voxels are a static luminance-derived reference, not dynamically updated neighbours. The reference bit is 1[256z < N floor((77R+150G+29B)/256)]. Seed errors are generated deterministically by mt19937_64, seed 20261209.

The packed candidate evaluator gathers 64 lanes per word, uses four bitplanes for s=2b+sum(six neighbours), evaluates the same 16 (threshold,bias) combinations as the scalar baseline, and uses population count of the XOR against the fixed target. Tie order is identical (incumbent first, then threshold and bias in increasing order, strict improvement only). The selected candidate is unpacked for a separate scalar output/port-intervention verifier and XOR residual round trip. Commits require non-increasing Hamming loss. This is adaptive discrete rule selection with direct access to the target, not learned generalisation or lossless compression of arbitrary dense data.

The horizon is an arbitrary precision decimal integer (up to 256 input digits). We interpret ((1,000,000)^3)^3 as 10^54 transitions. The runtime certifies only an explicitly executed prefix followed by a proven fixed point in the pair (activation field, current rule). The operator has no epoch dependence. Once G(S)=S, induction establishes G^m(S)=S for all m>=0. When the budget is exhausted without a fixed point or the requested horizon, the command fails rather than claiming a result. No arbitrary cycle detection or acceleration of nonstationary dynamics is provided.

## Certificate and trust boundary

JX80REC2 certificate: 8-byte magic; little-endian uint64 decimal horizon length; canonical ASCII horizon; little-endian uint64 side, executed prefix length, fixed-point flag and embedded checkpoint length; v0.1 checkpoint; SHA-256 digest of preceding bytes. The checkpoint binds decoded source RGB and size, seed-derived state, rule, prefix epoch, and original sequential receipt chain. The verifier independently reruns the scalar v0.1 prefix, compares the complete checkpoint byte-for-byte and verifies the last transition left both state and rule unchanged before permitting a skip. The skipped suffix is an inductive state-equivalence proof, not a regenerated sequential SHA-256 receipt chain, nor an independent cryptographic signature. Pin the file hash externally if you need authenticity. Query verifies the certificate before retrieving sampled or static procedural bits. No claim of global dense execution or real-time 10^54 physical iterations is made.

## Measured test run

See verification.txt for the historical local run on the original illustration (not included in this branch). The synthetic fixture has a different result; run smoke.sh to reproduce. 40^3 sampled voxels, five actual epochs, 10^54-5 logically skipped, 2,560,000 direct port intervention checks; reconstruction error 7986 -> 225. The 100-epoch packed-vs-scalar timing includes the scalar verifier and original receipt path; complete checkpoints match. Timing is local and workload-dependent. There is no new trained intelligence or beyond-SOTA claim. The previous 32-epoch result is preserved in the sampled activation field and selected rule, not in the changing epoch and receipt chain.
