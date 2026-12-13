# DMUMGIVC Omega3 — bitwise multimodal multimedia virtual computer

Research prototype, 2026-12-13. Architectural attribution: Dr. Matladi Maxwell Moagi; AI-assisted reference implementation.

All eight original C++ files are preserved byte-for-byte. The module combines five synthetic inputs (text, image, audio, video, geometry), sparse geometric ROM, reversible XOR differences, Morton addressing, a fixed integer ANN, a 20-opcode VM, two software rasterization paths, and transactional state comparison.

## Operational contract

- Byte torus: (Z / 10^12 Z)^3, 10^36 logical byte positions, 120-bit Morton addresses, 512-byte 8^3 tiles. RAM is a separate sparse word map.
- E = Morton ∘ Lz ∘ Ly ∘ Lx; D reverses the composition. D(E(X)) = X for valid objects.
- Bytecode: OP8 | A8 | B8 | C8 | IMM64, little-endian; 16 registers; bounded execution.
- Fixed 2→4→1 integer ANN selects image/video blends; host C++ computes features and materials.
- Candidate and reference must agree in canonical serialized state; failures preserve previous committed state. FNV-1a is not cryptographic authentication.
- Q = 10^9000 + 3 reduces to 3 mod 256 for repeated modular increment only.

## Reproduce

From this directory:

    sh test.sh

Or:

    g++ -std=c++17 -O3 src/multimodal.cpp -o multimodal
    ./multimodal run
    python3 verify.py run

Optional silent GIF (Pillow required): python3 replay_frames.py run replay.gif

Original receipts and log are in evidence/. A fresh local GCC run on 2026-12-13 reproduced all 24 receipts byte-for-byte. Expected totals: 5 objects, 6430 input bytes, 811 allocated tiles, 96 program bytes, 24 frames, 384 dual VM instructions, 31632 triangles, 1224405 depth writes, 5 rejected injected faults, 2823456 final state bytes. Floating-point cross-platform identity is not guaranteed.

## Limitations

Synthetic inputs, template intent, fixed ANN, host material generation, CPU rendering and shared geometry equations. No trained general-purpose ANN, Metal backend, dense physical 10^36-byte RAM, universal correctness proof, or cryptographic isolation is claimed. The inherited renamed base demo function emits a missing-return compiler warning; the multimodal entry point does not call it. Kept unchanged for source fidelity. Generated executables, raw frames, large snapshots and the original GIF overlay are excluded. The optional replay script creates a simple GIF from regenerated actual frames.

Original ZIP SHA-256: 079f4ba8e52b6a555bded5a5e21195c21ced61224ede83eacee0b8a7ab6b8b71.

No production runtime or API changes.
