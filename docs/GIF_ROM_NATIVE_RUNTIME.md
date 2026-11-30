# JARVIS-X GIF-ROM v0.1 — native temporal state profile

This is a bounded C++17 reference runtime aligned with ADR-016 candidate-first
transactions and ADR-017 operational encode/decode law. It is not a replacement
for the canonical VM or an implementation of its full typed-state ABI.

## Geometry and state

The logical field is a torus (Z/10^12 Z)^2, with 10^24 bit positions per
frame. Each axis uses decimal 1000 GB as a coordinate-count convention, not
a physical byte allocation. Each coordinate fits 40 bits; this profile stores
a pair of uint64 values rather than implementing packed Morton80.
The field is defined by a deterministic seed, translations dx/dy, inversion
flag and a sorted sparse XOR-residual set in base coordinates. Unallocated
coordinates are computed on demand. No dense field is allocated or traversed.

The fixed program performs a toroidal translation, global inversion and one
sampled five-input fixed-weight binary threshold-neuron update per transition.
It is not a trained ANN or general bytecode interpreter. The frame index is
monotonic, bounded by 1200 frames; the residual budget is 2048 coordinates.

## Native file and execution contract

A strict GIF89a subset uses application identifier JARVISXG001. Each frame
contains a versioned little-endian canonical payload (frame, seed, dx, dy,
inversion, ordered residual pairs, FNV-1a 64 checksum) followed by a standard
1x1 black/white preview. Application data uses GIF sub-block framing.
The ordinary viewer sees a single sampled bit, not a full state visualization.
The native reader accepts only this profile and fixed genesis, with size limits,
canonical round-trip, and exact deterministic transition replay.

The staged candidate is committed only if decode and canonical comparison
against the expected transition succeed; failed candidates leave state unchanged.
The checksum detects accidental corruption; it is not cryptographic
authentication or an adversarial trust boundary. The fixed replay rule checks
transition consistency, not external task correctness. Durable atomic file
promotion, shared Omega ledger, signed manifests and shared VM transaction ABI
remain future integration work.

## Build and execute

    cmake -S cpp_runtime -B build/cpp-runtime
    cmake --build build/cpp-runtime --config Release --target jarvisx-gif-rom
    ctest --test-dir build/cpp-runtime -C Release -R gif-rom --output-on-failure

On Unix single-config builds:

    build/cpp-runtime/jarvisx-gif-rom --emit 120 trace.gif
    build/cpp-runtime/jarvisx-gif-rom --replay trace.gif

The replay command verifies the entire bounded stream before pacing the
already-decoded states with absolute deadlines at a nominal 120 Hz. Its
reported scheduler_fps is a pacing measurement only, not live decoding,
ANN throughput, physical rendering or a real-time guarantee. Native GIF
preview timing is 20 ms per frame (50 FPS nominal); GIF cannot encode uniform
8.333 ms positive delays.

The CMake target participates in the existing C++ CI matrix. Tests cover
canonical round-trip, toroidal wrapping, inversion, corrupt and semantically
invalid candidate rollback, truncated stream rejection, emit and replay.

## Integration boundary

Native build and test integration is distinct from service/CLI dispatch in the
Python control plane, FS3D/ROM3D ABI adapters, packed Morton80 addressing,
cryptographic audit receipts, multimedia adapters, and hardware display
integration. Those are not provided by v0.1. The logical scale is not measured
operation throughput; arbitrary binary fields cannot be compressed into these
descriptors without storing their information.

