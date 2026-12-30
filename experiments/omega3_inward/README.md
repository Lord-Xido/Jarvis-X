# JARVIS-X Omega3 — inward 3D verification (bounded demonstrator)

Virtual domain: (Z/1000Z)^3, 1,000,000,000 logical addresses. Only 1,000 instances are allocated.

Build and run:

```sh
g++ -std=c++17 -O2 -Wall -Wextra -pedantic experiments/omega3_inward/optimized_inward.cpp -o /tmp/jx-inward
/tmp/jx-inward
```

Expected deterministic counters: 1,000 active instances; 1,000,000 repeated checks; 10/10 injected residual faults rejected. These are **expected** results, not GitHub CI results.

Invariants: exact coordinate round trip; independently recomputed deterministic encoding; approximate decoding; residual-assisted exact reconstruction; rejection of corrupted candidates.

Limits: This is an untrained, deterministic feature mixer, not Q/K/V attention or a trained ANN. The residual carries the information needed for exact reconstruction. No end-to-end 1000x acceleration has been established; do not compare verification-only timings against full-pipeline timings. Floating-point equality is valid here only for the bounded integer-derived test vectors and operations, not arbitrary real inputs. No cryptographic integrity seal is implemented.

Next: golden vectors, randomized boundary tests, CI with sanitizers, real transformer attention/training, and matched end-to-end baseline benchmarks.
