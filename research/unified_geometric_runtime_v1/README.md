# JARVIS-X Ω³ — Unified Geometric Intelligence Runtime v1.0
Reference research prototype, 2026-12-13. Developed as a consolidation of Dr. Matladi Maxwell Moagi's JARVIS-X research direction with AI-assisted implementation. Not a production OS or a legal IP determination.

## Reproduce
Linux/POSIX, C++17 compiler, OpenSSL development library, Python 3 and Pillow.
```
g++ -O2 -std=c++17 -Wall -Wextra jx.cpp -lcrypto -o jx
python demo.py
```
Demo creates deterministic standard PNG/GIF/WAV/TXT fixtures, converts to raw payloads, invokes the VM (which emits and reloads the demo binary), verifies output payloads and reconstructs standard files. Use a private trusted writable directory. Checkpoint is written by fsync + rename + directory fsync; it is not encrypted. No automatic checkpoint restore or multi-job WAL is implemented. File output and checkpoint are not one atomic multi-file transaction.

## ISA and memory
Little-endian 64-bit word: OP8|DST8|S1_8|S2_8 (reserved zero)|IMM32. Registers are 64-bit unsigned; arithmetic wraps modulo 2^64. SET 01, ADD immediate 02, MUL immediate 03, XOR immediate 04, LOAD 05, STORE 06 (address in S1 register), DEC 07, JNZ 08 (absolute instruction index), ENCODE 10, DECODE 11, FEATURE 12 (media id in immediate), FUSE 13, VERIFY 14, COMMIT 15, STENCIL 20 (ticks), TRAIN 30 (epochs), PREDICT 31, HALT FF. Hex opcodes. This is a new unified ISA subset, not binary-compatible with all earlier prototypes. Program is restricted to a complete demonstration job with terminal VERIFY COMMIT HALT. The main executable emits/reloads its built-in program; modify program() to change it. It is not an arbitrary .bin launcher.

Memory: canonical 20-bit XYZ fields, each coordinate <1,000,000; sparse 32^3 dense tiles (128 tile quota); CPU access limited to [0,64)^3; media protected in disjoint Z bands. Isolated candidate state is published only at HALT after digest recheck. On rejection prior in-process committed state stays unchanged. Semantic fuel is independent of physical dispatch; heavy kernels have an additional bounded work quota (abstract units, not a wall-clock timeout). All verified jobs must reconstruct four streams, produce fused features, train/predict and run a stencil.

## Mathematical scope
Affine instruction consolidation over Z/(2^64), starting at the actual program counter (no branch remapping); preserves semantic fuel and final committed state. XOR seven-point stencil on 32^3 torus: commuting shifts give F^(2^k) dyadic stencil and F^16=I. Verification runs the conventional stencil independently. Not a universal speedup. No exhaustive hypervolume search. Stencil buffers and ANN parameters are ordinary contiguous C++ arrays, not yet allocated via the shared tiled MMU.

ANN: 4 inputs, 8 tanh hidden units, 1 sigmoid output, 49 trainable parameters, supervised SGD, 600 epochs over first 64 synthetic samples, 32 held-out samples. Label is XOR of high/low video brightness and high/low audio amplitude. Constant image and text features are included. Held-out samples follow the same synthetic distribution; no evidence of general semantic understanding or adaptive compiler learning. Media codecs are a Python adapter, not native C++ codecs; reconstruct decoded RGB, PCM, text payloads, not necessarily identical encoded containers. GIF timing 10 fps, audio 640 Hz, 64 samples per frame. Fixed dimensions in this demo. No real-time throughput measured.

## Verification limitations
SHA-256 digest binds canonical snapshot + program + version; unsigned digest, not proof of authenticity. Input references, training provenance, platform identity and authorisation are not cryptographically bound independently. Media verification compares live memory and raw input; feature checks reuse the signal extraction formula, not an independent implementation. Neural prediction checks consistency, not semantic correctness. Verification uses same executable, not separate trusted process. Negative tests are selected internal fault-injection checks, not security certification. ASan/UBSan run covers demo only. No multi-tenant sandbox, encryption/key management, cross-platform deterministic floating-point contract, ANN model persistence loader, network/distributed execution, general scheduler, arbitrary external program launcher, mobile packaging or production deployment. This is not all historical JARVIS-X systems consolidated.

## Repository contents
- jx.cpp: complete C++ runtime and regression tests.
- demo.py: deterministic synthetic media adapter and reproducibility script.
- program.bin: original 240-byte VM bytecode; the demonstration regenerates it.
- results.txt and sanitizer_results.txt: recorded local execution outputs (not GitHub CI results).
- SHA256SUMS: original checksums for the five byte-identical implementation/evidence files.
- verify.sh: clean-directory build and replay, with optional sanitizer build.

The repository intentionally omits generated raw streams, media, checkpoints and host executables. Running the demo creates these outputs in a trusted writable directory. The research archive was larger than this source-oriented repository snapshot. No arbitrary external bytecode loading, native iOS deployment or production sandbox is claimed.

Run `sha256sum -c SHA256SUMS` to verify the original tracked implementation and evidence, and `bash verify.sh` to reproduce the demonstration without changing tracked files. Use `bash verify.sh --sanitize` for AddressSanitizer/UndefinedBehaviorSanitizer. Floating-point receipts can vary across platforms; correctness checks compare reference and optimised paths within the same run.
