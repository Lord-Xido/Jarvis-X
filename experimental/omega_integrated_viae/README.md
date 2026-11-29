# JARVIS-X Ω³ — integrated virtual information arithmetic engine

Research reference implementation of Dr Matladi Moagi's virtual computational organism, 2026-11-29. This is an isolated file-level codec experiment, not a replacement for the main runtime.

## Mechanics
- Logical domain: (Z/1,000,000 Z)^3; 60-bit Morton coordinates; no dense allocation.
- 4096-byte physical blocks, causal Morton traversal, tile sizes 4, 8 and 16.
- Eight deterministic spatial features and an adaptive Q16.16 linear output neuron with bounded weights.
- XOR residual: R = B XOR P; B = R XOR P. Decoder regenerates predictions from reconstructed causal predecessors.
- Candidate adaptation: 1000 iterations, separate training/validation blocks within each file, held-out blocks reserved for evaluation. Accept smaller compressed residuals, breaking ties by squared prediction error.
- Compare neural-residual zlib, native-order zlib and raw payloads; retain smallest complete archive. Store genome and source/archive SHA-256 digests in JXOMEGA1 container.
- No authenticated encryption, semantic ANN, distributed agents, arbitrary executable self-modification or autonomous replication. Hashes detect corruption against a trusted reference; they are not authentication. Archive inputs must be bounded and treated as untrusted.

## Prior experiment (reported receipt, not fresh GitHub CI)
| Metric | Value |
|---|---:|
| Iterations | 1000 |
| Morton round trips | 1000000 |
| Accepted candidate changes | 252 |
| Corruption rejections | 150 |
| Files reconstructed byte-exactly | 7 |
| Raw bytes | 3270395 |
| Native / selected archive bytes | 2754865 |
| Neural archive bytes | 2971161 |
| Native encode/decode/verify milliseconds | 76.6681 |
| Neural encode/decode/verify milliseconds | 183.064 |

The native codec won every complete-file comparison. The neural path was slower; no 1000x system-wide speedup or semantic intelligence is demonstrated. The original media and uploaded source are not published with this PR. The test below uses newly generated synthetic fixtures and does not reproduce the prior corpus or its exact mutation counts.

## Reproduce
Dependencies: C++17 compiler, zlib development headers, OpenSSL libcrypto development headers, Python 3 and POSIX shell.
From this directory:
```sh
bash smoke_test.sh
```
Manual use:
```sh
g++ -O3 -std=c++17 jarvis_omega_integrated.cpp -lz -lcrypto -o omega
./omega run output input.bin
./omega decode output/0_input.bin.jxo recovered.bin
cmp input.bin recovered.bin
```
The run command requires at least one input and enforces an aggregate 64 MiB input cap; it skips learning for files with fewer than two training blocks. Use a dedicated output directory and distinct decode output paths. For a release, add malformed-header, truncated archive, empty/tail-block and resource-limit regression cases, independent reference decoding, and native multimedia sample adapters.

## Next steps
Native pixel/audio/frame adapters, versioned metadata, streaming allocation, independent reference decoder, authenticated archives where required, controlled multi-run performance measurements and CI integration. Keep the acceptance verifier outside the freely mutable candidate genome.
