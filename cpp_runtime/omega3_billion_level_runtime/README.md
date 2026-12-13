# JARVIS-X Omega3 — Recursive Inward 3D C++ Runtime v1.0

Geometry: (Z / 10^1,000,000,000 Z)^3, with 10^3,000,000,000 logical positions. One 64-bit unsigned word per logical voxel. Absent voxels are zero. This is a virtual address space, not physical memory.

## Build and run

```sh
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror omega3.cpp -o omega3
./omega3 --self-test
./omega3 --emit-demo demo.om3
./omega3 --run demo.om3 1000000000
```

The C++ Builder assembles programs. Edit `demo()` or create your own Builder program, recompile, then serialize via `encode`. The CLI accepts the serialized program. The source's self-tests illustrate custom programs. The bytecode file is portable and is not an operating-system executable.

## Geometry and state

Addresses are canonical least-significant-first run-length sequences of base-1000 digits. Each digit is x + 10*y + 100*z. Each sequence has exactly 1 billion digits, represented as run lengths when compressible. All three coordinate sequences are reversibly encoded/decoded. +/-1 shifts implement toroidal carry/borrow, including long runs. Sparse memory stores nonzero words only. There are 16 persistent word registers and 16 persistent geometric address registers. Word arithmetic is unsigned modulo 2^64. The stencil reads the current staged center and six toroidal neighbors, XORs their words, and returns the result in a word register; it does not update neighbors automatically.

## Wire format

All multibyte integers little endian. Header: ASCII OM3, version byte 1, uint32 address count, uint32 instruction count. For each address: uint32 run count, then pairs (uint32 length, uint16 digit). Instructions: OP8, A8, B8, C8, IMM64 (12 bytes). A, B, C must be 0..15. Opcode numbers correspond to the enum order:

| Opcode | Name | Semantics |
|---:|---|---|
|0|NOP|No operation|
|1|LI|w[A] = IMM|
|2|MOV|w[A] = w[B]|
|3|ADD|w[A] = w[B]+w[C]|
|4|XOR|w[A] = w[B]^w[C]|
|5|MUL|w[A] = w[B]*w[C]|
|6|SETA|a[A] = pool[IMM]|
|7|SHIFT|a[A] = a[B] shifted on axis C (0=x,1=y,2=z), IMM 0=-1, 1=+1|
|8|LOAD|w[A] = memory[a[B]]|
|9|STORE|memory[a[A]] = w[B]|
|10|STENCIL|w[A] = XOR of center at a[B] and its six neighbors|
|11|ASSERT|Fail unless w[A] == IMM|
|12|HALT|Finish epoch; must occur at end|

## Inward loop and verification

Encode/decode the original bytecode, repeatedly optimize and round-trip candidate until stable. For each epoch, execute original and optimized from identical committed state, compare entire resulting memory and both register banks, verify address-register round-trips, and only then commit. An exception leaves that epoch uncommitted; earlier epochs remain committed. Exact fixed-point detection allows the remaining repetitions to be skipped if the complete resulting state equals its input and the program is deterministic and unchanged. The test requests one billion epochs and executes two before detecting the fixed point. A changing counter executes 1,000 actual epochs with zero skips. Optimization does not constitute a measured runtime speedup: verification executes both programs. `test-results.txt` includes actual timings for the test environment, which vary.

## Limitations

Reference implementation, not a general C++ compiler, native JIT, ANN training system, distributed cloud, or production sandbox. No cryptographic authentication, checkpoint persistence or automatic physical scaling. In-memory state cloning and exact comparisons limit throughput. The default budget is 1,000,000 physically executed epochs per invocation, and the epoch argument is uint64. Address sequences are limited to 1,000,000 runs, programs to 1,000,000 instructions and 10,000 constants, and CLI files to 64 MiB. Arbitrary incompressible billion-digit addresses are therefore not all materializable by this bounded implementation. Sparse/procedural state and fixed points are mathematical compression, not execution of all independent positions. A bytecode file should not be trusted as authenticated merely because it parses.

Files: omega3.cpp, demo.om3, test-results.txt, sanitizer-results.txt, README.md. Build from source on your own platform. No iOS native executable is supplied.
