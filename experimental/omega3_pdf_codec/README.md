# Ω³ PDF codec

This experimental C++17 command-line tool stores a PDF and a verified RGB cache in
one JXPDF001 archive. The original bytes are authoritative. The archive can be
larger than the PDF because it includes cached pixels, block headers and hashes.
The cache covers the first 1–16 pages, clipped to the actual document length.
Decoding restores the whole PDF, including pages outside the cache.

## Build and run on Linux

Install a C++17 compiler, Make, OpenSSL development headers, zlib 1.2.9 or newer,
Poppler utilities and Python 3 for the test suite.

```sh
sudo apt-get install g++ make libssl-dev zlib1g-dev poppler-utils python3
cd experimental/omega3_pdf_codec
make test
./jxpdf fractal example.pdf
./jxpdf encode example.pdf example.jxpdf 4 999999999999999999
./jxpdf verify example.jxpdf
./jxpdf decode example.jxpdf recovered.pdf
cmp example.pdf recovered.pdf
./jxpdf page example.jxpdf 0 first.ppm
./jxpdf map 999999999999999999
```

The last two encode arguments are the maximum page count (default 4) and the
zero-based virtual address of the first page (default 0). The page command
accepts a zero-based **cache index**. The map command accepts a virtual address.
Successful commands write JSON to stdout. A failure writes a diagnostic to
stderr and returns a nonzero status. Use distinct input and output paths.
Successful publication replaces an existing destination by same-directory rename.
There is no power-loss durability guarantee.

## Execution and verification

- The page domain contains 1000^1000 = 10^3000 addresses. Split a zero-padded
  3,000-digit page index into 1,000 base-1000 digits. Digit positions 3k,
  3k+1 and 3k+2 from the right become digit k of x, y and z. The three axes
  have 334, 333 and 333 digits respectively. The full document range must fit.
- Inputs are at most 32 MiB and must begin with the PDF header. Encoding calls
  pdfinfo and pdftoppm through argv. Each child has limits of 30 CPU seconds,
  a 45-second alarm, 768 MiB of address space and 64 MiB per output file.
  Use trusted documents and trusted executables on PATH. These limits do not
  isolate a PDF parser from the host. Archive verification and extraction run
  without Poppler. The example generator uses four views of a 64³ Mandelbulb.
- The cache holds at most 16 pages with longest side 512 pixels. Stored tiles
  span 32 × 32 × 4 RGB8 samples (12,288 bytes). The physical z coordinate is
  a page in the cache. Space outside rendered pages is white. At most 1,024
  tiles are encoded. The archive cap is 64 MiB. The process keeps the PDF,
  candidate archive, page buffers and verification copies in memory.
- A fixed linear predictor uses left, upper and previous-page values of the
  same channel within a tile. Missing neighbours are 255. The estimate is
  floor((wL L + wU U + wZ Z + 2) / 4). Residuals subtract the estimate modulo
  256. The decoder adds it back using previously restored bytes. There is no
  training or persistent model update.
- For each tile, start with raw bytes, then try zlib and the seven predictor
  modes in order. Keep only a strictly smaller candidate that decodes exactly.
  Encode checks the entire resulting archive against the source PDF, metadata
  and RGB buffers before publication. Verify checks the stored structure and
  digests. It does not re-render the PDF or authenticate the author.
- The self-test uses seed 1234567 for 1,000 address round trips and 112
  predictor tests. The integration suite additionally uses independent
  pdftoppm calls, pdfunite, deterministic replay, range boundaries and fault
  injection. Reproduction of compressed bytes depends on the renderer, fonts,
  zlib and math environment. The PDF recovery check always uses byte equality.

## JXPDF001 wire format

All integers are unsigned little-endian 32-bit values. All digests are the
32 binary bytes of SHA-256. Streams are read sequentially.

1. Eight ASCII bytes `JXPDF001`, source byte count, document page count,
   cached page count, address byte count, then the canonical decimal base
   address in ASCII. Zero is written as `0`.
2. One source block using mode 0 or 1.
3. For each cached page, its width, height and digest over unpadded, row-major
   RGB8 bytes. No PPM header enters this digest.
4. Brick count 256 × ceil(cached pages / 4), then blocks with x varying
   fastest, followed by y, then z. Within a block channels vary fastest,
   followed by x, y and page.
5. A digest over everything preceding it, with no trailing data.

A block contains mode, raw length, stored length, digest over reconstructed
bytes, then exactly the stored number of bytes. Mode 0 stores raw bytes,
mode 1 a single zlib stream, and modes 2–8 a single zlib stream of residuals
with weights (4,0,0), (0,4,0), (0,0,4), (2,2,0), (2,1,1), (1,1,2), (1,2,1)
respectively. Each block is independent. A different format needs a new magic.

See [ADR-040](../../docs/adr/0040-jxpdf.md) and
[issue #589](https://github.com/Lord-Xido/Jarvis-X/issues/589).
