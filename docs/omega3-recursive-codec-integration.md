# JARVIS-X Ω³ — Recursive 3D codec integration

## Existing repository baseline
The existing `apps/jx3d-world-web/cpp/jx3d_codec.cpp` is a C++20 3D volume codec. Its lossless mode supports exact reconstruction of a cubic byte volume. The CI workflow in this branch compiles it and verifies byte equality, corruption rejection and truncation rejection.

## Proposed distinct engine
The standalone `jarvis_x_omega3_codec.cpp` prototype discussed on 2026-12-28 is a **different** C++17 file-oriented, blockwise RAW/zlib codec with a sparse virtual `(Z/10^6Z)^3` address domain, SHA-256 file integrity, and 1,000 compression-candidate iterations per nonempty block. Its JX3D container format must **not** be assumed compatible with the existing C++20 volume codec. It is not included in this PR because its exact source has not yet been transferred through the GitHub connection.

## Next integration gate
1. Add the exact standalone C++17 source and specify its independent container magic/version.
2. Add bounded streaming and atomic output publication.
3. Run independent round-trip tests on source, PDF, empty, random, multi-block and corrupted files.
4. Benchmark runtime and compression against RAW and zlib baselines; record SHA-256 of inputs and decoded outputs.
5. Only then consider container-format interoperability or merging.

**Verification scope:** the included CI tests validate the existing C++20 volume codec only. No claim of a deployed cloud service, universal PDF processing or a million-step runtime benchmark is made.
