# JARVIS-X Ω³ native mobile ANN swarm

Bounded C++17 reference of the 8³ periodic mobile-derived neural swarm. Outer torus side is symbolic 10^(9*10^45), not a physical allocation. Each active node models six local CPU lanes, sixteen neural outputs, a sixteen-component message state and 1 TB sparse logical NAND. Six host threads implement synchronous six-neighbor message passing. Three representative nodes render 1290×2796 RGB8 frames, comparing serial and parallel results.

## Reproduce
Install a C++17 compiler, CMake, zlib and OpenSSL development packages, and Python 3 with NumPy. Run from this directory:

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --parallel
    ctest --test-dir build --output-on-failure

The seed-41 fixture generator reuses the earlier trained 81 fixed-point readout coefficients; it reproduces the original fixture byte-for-byte locally. It is a synthetic cross-language regression oracle, not a new dataset or a new training run. The original C++ state root is 6d49136e5c418c80bd1e1468a52fc269f7f39f1c311505f8f00116489a57c28b. Native replay verifies 512 records, 8192 final hidden components, 512 predictions, 48 rejected corruptions, and three native-size serial/parallel frame pairs. Generated fixture and PPM are build outputs.

## Architectural contract
The existing [swarm ISA](../../docs/DR_MOAGI_3D_SWARM_BYTECODE_ISA.md) provides the conceptual opcode mapping; this reference executes functions directly, not 256-bit bytecode. The active torus is a periodic quotient, not arbitrary global residency. Storage is in memory and SHA-256 is an integrity check against a trusted reference, not authentication. No iOS or A17 ISA emulation, physical GPU, persistent transactions, global RAM enforcement or physical 512 TB allocation. Fault rejection preserves in-memory accepted records; no production security or general intelligence claim.

This isolated module does not change existing runtime interfaces.
