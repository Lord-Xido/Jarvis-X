# JARVIS-X Ω³ native neural lattice pixel decoder

Isolated C++17 research fixture derived from the 10 December 2026 million-cubed neural lattice and pixel decoder. No existing codec, VM, or authorization gate is replaced.

- Logical torus: (Z/1,000,000 Z)^3, 10^18 possible addresses, checked 60-bit coordinate keys.
- Actual working window: 64^3 cells, local coordinates -31..32. Zero-preserving fixed-weight integer recurrence, synchronous six-face reads and sparse candidate scheduling. Fixed 22-tick causal bound; no training.
- RGB atlas: 512x512, 8x8 depth slices of 64x64. R=activation A, G=memory B, B=255 iff A or B is nonzero. Atlas position u=x+64(z mod 8), v=y+64 floor(z/8), using zero-based local array coordinates.
- Decoder verifies the occupancy channel; this is redundancy, not cryptographic authentication. Evolution is lossy, although the pixel mapping is reversible. Canonical P6 PPM only, no PNG parser.
- Exact reciprocal arithmetic tested for all numerators 0..4989 (/10) and 0..1530 (/6).

Build and verify:

    cmake -S cpp_runtime/neural_lattice_pixels -B build/neural-pixels -DCMAKE_BUILD_TYPE=Release
    cmake --build build/neural-pixels
    ctest --test-dir build/neural-pixels --output-on-failure

Generate and decode in a dedicated scratch directory (existing output files can be overwritten):

    mkdir -p /tmp/jx-pixel-demo
    ./build/neural-pixels/jarvisx-neural-pixels /tmp/jx-pixel-demo/tick_ > /tmp/jx-pixel-demo/decoded.csv
    ./build/neural-pixels/jarvisx-neural-pixels --decode /tmp/jx-pixel-demo/tick_22.ppm

Acceptance fixture: 23 states including initial zero state, 31,024 candidate evaluations, 4,426 final active cells. Native exhaustive tests cover 65,536 byte pairs and 262,144 coordinate mappings; the Python oracle independently checks every active state and every atlas byte, plus malformed PPM rejection. Generated outputs are not committed.

This does not allocate the full torus, provide arbitrary global tile execution, implement authenticated checkpoints, or establish a throughput improvement. PPM snapshots need external epoch/origin metadata for general use; the fixed origin is implicit in this fixture. The CLI is a local trusted-input research tool, not an adversarial network parser. No production deployment or main-branch integration is proposed.
