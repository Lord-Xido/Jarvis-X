# JARVIS-X Ω³ bounded renderer prototype

This directory is a reproducible **C++17 reference experiment**, not a trained ANN or an 80K benchmark.

## Build and execute

```sh
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic omega3.cpp -o omega3
./omega3
```

Output: `omega3.ppm`, a 256×144 P6 RGB image. No external dependencies.

## Computational contract

- 1024³ **logical** Morton-addressed coordinates; no dense lattice allocation.
- Deterministic integer procedural sphere and background.
- 32×32 tiles with clipped boundary tiles.
- Reversible row-local RGB predictor/residual encoding.
- Exact decoded-byte comparison, coordinate-based pixel checks, Morton inverse tests.
- Injected encoded-data corruption must cause a mismatch.
- The PPM payload is assembled into a full small framebuffer; a true streaming file writer is future work.

## Limitations and acceptance gates

- The pixel reference check reuses the procedural pixel function, so it is **not independent renderer verification**.
- No SHA-256 seal, ANN inference, car model, 80K run, or performance improvement has been established.
- CI compiles and runs the bounded test and checks PPM header and length.
- Before an 80K claim: independent reference renderer, streaming output, cryptographic integrity, peak-memory measurement, full coverage tests, and recorded throughput are mandatory.
- Virtual `1000^1000` optimisation iterations are a symbolic search-space definition, not executed work.

Keep the pull request draft until all intended acceptance gates pass.
