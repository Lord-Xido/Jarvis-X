# JARVIS-X Ω³ million-PDF ROM / C++ runtime integration

A 100-page master addresses 1,000,000 logical PDF genomes (100 banks × 10,000 slots). Each original genome contains a 1024³-bit, 128 MiB inner volume, with 32³-bit tiles and a shared nine-word C++ ISA. The outer ANN (5→8→3) predicts the codec; exhaustive candidate evaluation is the correctness authority. The inner C++ policy is measured codec selection, not a trained ANN.

The three original source files are preserved exactly. The new bounded orchestration bridge executes a trusted, locally compiled C++ VM on requested genomes, verifies each complete round trip, and optionally reuses an identical deterministic result within a single run. The cache key includes the complete genome digest and VM digest. No mutable state, neighbour messages, new external input or side effects are cached. This is serial execution reuse, not a parallel hypervisor or autonomous evolution. PDF snapshots are data, never executable authority.

## Build and verify

From this directory (Python 3.10+, C++17, zlib and OpenSSL development headers):
```sh
python -m pip install pymupdf numpy
g++ -std=c++17 -O2 -Wall -Wextra omega3_pdf_vm.cpp -lz -lcrypto -o omega3_vm
./omega3_vm selftest
python JARVIS_X_million_engine.py verify /path/to/JARVIS_X_Million_PDF_ROM.pdf
python JARVIS_X_million_engine.py get /path/to/JARVIS_X_Million_PDF_ROM.pdf 999 999 recovered.pdf
python omega3_pdf_fs.py volume ./omega3_vm recovered.pdf recovered.bin
python run_swarm.py /path/to/JARVIS_X_Million_PDF_ROM.pdf ./omega3_vm 0 999999
python run_swarm.py /path/to/JARVIS_X_Million_PDF_ROM.pdf ./omega3_vm 0 999999 --no-reuse
```

The last two commands compare deterministic execution reuse with sequential independent execution. No speedup is asserted without measured timing. Up to 64 distinct addresses per run. No GPU or distributed execution.

## Original artifacts (external; not committed)

- JARVIS_X_Million_PDF_ROM.pdf SHA-256: b70fd0fab6a0f41b76acbdaf01cf3b90c7e4acf1c14242096e3223e624d80b6e
- JARVIS_X_Omega3_PDF_ROM_v2.pdf SHA-256: a836d655c4b4cdf9331a06ff79ac3838037b97be53c6ae54fd2f5e4a15ded082
- Recovered original inner volume SHA-256: 317fa3f71f2d30c05de18c94be2ada68d5ecc4ec283ba4af1bd9250a636dae21

Local re-verification on 2026-11-29: 1M outer address round trips; C++ selftest (32,768 tile addresses, 1M sampled bit addresses, 1,000 codec trials, bounds and injected fault rejection); final instance recovered exactly; full 128 MiB inner volume decoded with expected hash. These tests are not a million-runtime execution benchmark.

## Boundaries

The PDF binaries are intentionally external to this public Git repository; supply the exact original files above. The original adapters are reference implementations and are not hardened against arbitrary hostile PDF inputs, concurrent writers or untrusted executable paths. Use trusted artifacts and isolated local execution. Hashes provide integrity checks, not authorship authentication. The bridge does not publish modified PDFs; the original outer put/reset tools implement verified snapshot publication. Full-scale parallel scheduling, cross-engine ANN communications and training remain future work.
