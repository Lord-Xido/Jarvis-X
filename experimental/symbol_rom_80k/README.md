# JARVIS-X Ω³ — Virtual 80K/240 Symbol-ROM v1

Integration candidate; complements [native GIF-ROM](../../docs/GIF_ROM_NATIVE_RUNTIME.md) and Cloud Vision-ROM v3 (PR #546, merged). This is a procedural source-byte field, not a literal 80K GIF or a trained code-generation ANN.

## Geometry and semantics

- W=80,000, H=45,000, nominal logical cadence f=240 Hz, 1,000,000 logical frames. No realtime scheduler or full raster is materialized. GIF89a dimensions and delay granularity cannot express this canvas and uniform cadence; an actual GIF is not emitted.
- One indexed pixel per ASCII byte or one 8×8 glyph cell per byte. Glyph mode is an address layout, not rasterized font data. Let w=floor(W/g), h=floor(H/g), A=w*h; address i=t*A+y*w+x. Inverse divides by A and w. BigInt avoids float rounding. Lines may cross frame boundaries; 64 bytes include padding and LF.
- C(i) = byte i mod 64 of G(floor(i/64)), G is a typed template for a unique constexpr declaration with 16-digit hexadecimal index and XOR-derived 64-bit constant. This is deterministic structured C++ generation, not independent semantic reasoning. Bounded reads and rectangular tiles each allow at most 1 MiB. No generated code is executed automatically by the library.
- Indexed capacity: 864,000,000,000 symbols/s, 13,500,000,000 equivalent 64-byte lines/s. Glyph capacity: 13,500,000,000 symbols/s, 210,937,500 equivalent lines/s. These are virtual addressing rates, not measured emissions or compilations. Actual output requires bandwidth and computation; only sampled reads are verified.

## Verification

Run in this directory with Node 18+ and a C++17 compiler:

    node test.mjs
    g++ -std=c++17 -Wall -Wextra -pedantic-errors generated.cpp -o generated
    ./generated

The selftest verifies address bijection at edges, frame crossing, deterministic reconstruction, tile extraction, bounds and line widths. The CI compiles and executes a bounded 128-declaration fixture. A local JS selftest was executed in the integration session; compiler checks are pending CI. No runtime claim is made for the entire symbolic field.

## Unified-runtime bridge

The sibling cloud_runtime/unified_verified_v1 directory stages recovered core source and a newly authored worker/test adapter. Future work: pass bounded symbol tiles as source bytes into Store.ingest, map typed templates to JXIR/1 through validated adapters, then compare native/reference output, semantic compile tests and encrypted CTR commit. Keep source bytes, decoded glyphs and executable semantics distinct. Arbitrary code cannot be represented by a compact generator without retaining missing information. Candidate generation does not authorize arbitrary execution or self-modification.
