# JARVIS-X Hypergeometry ANN PDF-ROM v1.0

The symbolic 3D domain has cardinality (10^12)^(10^24), with axis length 10^(4*10^24). Bounded sparse paths, not dense allocation, route four independent 1024^3 packed-bit banks. The fixed-weight signed residual controller selects a correction depth from {0,1,2,4}. Transactional checks preserve source bits, check reconstruction and reject injected constraint/integrity faults. The optical model is synthetic.

## Reproduce

Requires Python 3, PyMuPDF and a C++17 g++ compiler.

    python -m pip install pymupdf
    python engines/hypergeometry_pdf_rom/build_pdf.py hypergeometry.pdf

The builder checks exact source hashes against manifest.json, compiles, runs the self-tests and 1000-frame simulation, verifies all seven attachment SHA-256 digests, builds a PDF-ROM and extracts/replays it. The generated one-page PDF is a functional equivalent of the original five-page document, not a byte-identical copy of the original PDF. Its seven payloads match the pinned original manifest. SHA-256 hashes are not signatures. Only execute trusted source.

## Expected evidence

- 1,000,000 Morton tests; 100,000 symbolic path/radix tests; 196,608 scalar ANN cases.
- 1,000 frame transactions; 998 candidate accepts, 2 injected fault rejects, zero committed violations.
- Baseline SSE 1,183,472,640; committed SSE 2,363,568; checkpoint 197,589 bytes.
- Byte-identical trace, checkpoint and output replay.

This is a standalone experimental engine, not yet wired into existing runtime entry points. It does not provide arbitrary full-length addresses, dense physical execution, learned weights, native PDF execution, physical OLED feedback or full-resolution real-time performance.
