# JARVIS-X Omega3 Adaptive Geometric VM v3.0

Research prototype, 2026-12-15. Dr Matladi Maxwell Moagi's JARVIS-X research programme.

A sparse, single-threaded toroidal VM with N = 10^24 per axis, 10^72 logical positions and 240-bit packed addresses. Four interleaved lanes route 8x8 matrix pages to four hash-table banks. Each exact z plane has independently keyed pages. The 192-byte page is losslessly mapped to RGB (A,B,C), with C = A B mod 17. The ANN uses an identity input projection, damped recurrence and a trained integer perceptron output layer. The startup tuner compares two incremental kernels with a full-recomputation oracle; the fastest of the two incremental kernels is selected.

## Reproduce (Linux, GCC, Boost headers, OpenSSL development library, Python NumPy and Pillow)

Run inside this directory:

    g++ -std=c++17 -O3 engine.cpp -lcrypto -o engine
    ./engine > results.txt
    ./engine --reference
    python3 verify.py

This generates the ROM, trace, timing results, checkpoints, RGB PNGs and independent NumPy comparison. The native executable generates the fixed demo ROM and loads it from disk. A 100-byte ROM contains ten instructions with format [opcode:u8, register:u8, immediate:u64 little endian]. STEP is a native host kernel. Registers, branches, CALL/RET, scratch RAM and TRAIN are supported. The demo performs 1,000,000 verified STEP operations with a checkpoint at 500,000. Verify.py checks PNG payload round trips and runs a separate resume process.

## Recorded evidence

See recorded_results.txt and recorded_external_checks.json, from the original local research run. The exact original source and ROM are committed (Git blob SHA-1 0e293f484d08009e17e6ae04992aad834e5a6c0d and cfffa289d9902e9c2c2c76f972dd9c8cace23f89). Kernel choice and timing are machine-dependent; the final digest incorporates the chosen kernel, so compare resume against the final digest from the same run. Generated checkpoints and GIFs are not committed.

## State format and boundaries

JX3D version 1, little endian, deterministic sorted page keys, RGB payload per page; persistent state includes ROM, PC, registers, stack, scratch RAM, lane PRNG and activations, weights, counts, kernel ID. Scratch temporaries within STEP are not checkpointed. PNG stores an 8-byte little-endian payload length followed by serialized bytes and zero padding. **Use trusted checkpoints only.** SHA-256 is a fingerprint, not authentication; the restore parser is not hardened for hostile inputs. No untrusted programs, network access, GPU or distributed execution. The 10^72 positions are logical, not physically allocated. The synthetic held-out task is predicting the argmax of an input row from recurrent hidden state; the output layer is trained before inference. The recorded 36.62% accuracy is not general intelligence. No claim of SOTA or hardware acceleration. This isolated experiment does not modify the existing production runtime.

## Acceptance

- One million matrix, ANN and pixel checks.
- All allocated pages pass the native final audit.
- All 8,192 kernel cases match independent NumPy arithmetic.
- Lossless PNG decode and separate-process checkpoint/resume reproduce the same final state digest.
- Re-run on repository CI before merging; recorded local results are not CI certification.
