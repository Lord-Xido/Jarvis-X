# JARVIS-X Ω³ — Operational acceptance matrix

This document distinguishes verified tests from engineering goals. Passing CI is not proof of general correctness, speed superiority, 1 TiB physical processing, trained intelligence, or production readiness.

| Milestone | Acceptance evidence | Current disposition |
| --- | --- | --- |
| Formal byte round-trip | D(E(x)) = x, byte comparison and SHA-256 | Previously passed on bounded fixtures |
| Native C++ build | g++ C++17 both codec and adapter | Previously passed in GitHub CI |
| Multimedia interoperability | Encode/decode 8 real generated media formats; independent FFmpeg decode | Previously passed in GitHub CI |
| Invalid stream rejection | Corruption, truncation, duplicate, trailing, wrong reference | Expanded tests committed; rerun pending |
| Bounded larger data | 16 MiB and 64 MiB repetitive/random byte-exact tests | Expanded tests committed; rerun pending |
| Performance qualification | Multiple controlled repetitions, baseline alternatives, CPU/RSS/environment metadata | OPEN |
| Large-file streaming | Real >= 1 TiB file, resource accounting, interrupted I/O recovery | OPEN; virtual addressing is not physical processing |
| Security hardening | Sanitizers, fuzzing, authenticated integrity, threat model, dependency review | OPEN; CRC32 is not authentication |
| Cross-component compatibility | Independently written decoder, format versioning and golden vectors | OPEN |
| Production readiness | Service/API, authorization, observability, deployment, rollback, load and recovery tests | OPEN |
| ANN / multimodal intelligence | Trained model, external datasets, task-specific quality evaluations | OPEN; reversible codec is not a trained ANN |

## Release gate

Release is authorized only if every required milestone is explicitly satisfied by reproducible evidence and accountable human approval. Do not silently convert targets into achieved results.

## Verification invariant

For any accepted finite input x: decode(encode(x)) == x. A SHA-256 comparison supplies a strong independent diagnostic; it is not an authentication mechanism without a trusted reference digest. The logical virtual 3D map does not imply proportional physical memory allocation.

## Benchmark interpretation

The 16/64 MiB test is a single-run CI diagnostic. Compare operation times only on identical workloads with measured system context. Never interpret a small encoded repetitive sample as general compression performance.
