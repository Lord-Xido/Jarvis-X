# JARVIS-X temporal ROM interchange v1

This is a shared, bounded checkpoint transport derived from the GIF-ROM swarm
experiment. It complements ADR-016/017; it does not replace their verification
or promotion contract. Existing engines continue to own their state, semantics
and execution. The Python control-plane codec is usable by any engine that
exports canonical bytes. It does not imply all current engines are migrated.

## Operational law

For engine-specific canonical bytes B_t, encode a full snapshot or a sorted
sparse XOR list relative to B_(t-1), choosing the latter only when strictly
smaller. Decode restores the exact bytes and verifies the SHA-256 digest of
the record and reconstructed state, sequence, predecessor and canonical
encoding. The genesis snapshot is full. Size changes force full snapshots.
Each sparse entry is uint32 offset plus nonzero uint8 XOR; application order
is canonical. GIF89a 1x1 black preview and JXSTATE0001 application extension
carry records. This is a distinct profile from JXROM3D0001 (swarm) and
JARVISXG001 (single-engine C++ reference).

## CLI

    jarvisx-temporal-rom pack trace.gif state0.bin state1.bin
    jarvisx-temporal-rom verify trace.gif
    jarvisx-temporal-rom verify trace.gif --root TRUSTED_HEX_ROOT --recover-last recovered.bin

The CLI verifies the whole stream before writing output. Output replacement is
atomic at the file level on supported local filesystems; directory fsync,
multi-file transactionality and crash-durable state promotion are not claimed.
The caller chooses the output path; do not point recovery at live state.
The resulting file is a recovered artifact, not an authorized live checkpoint.

## Adapter and promotion contract

Each subsystem must supply a versioned canonical state serializer, a
deterministic application-specific verification rule and its own authorized
transaction boundary. Python decode accepts an optional verifier(previous,
candidate) callback. Its success is not authorization. The iterator's records
are provisional until exhausted, especially when an external root is supplied.
Never execute embedded source or bytecode simply because it was recovered.
SHA-256 detects corruption and establishes consistency against an independently
trusted root; a self-reported hash chain is not authentication.

Migration targets: ROM3D instruction/VM snapshots, FS3D sparse storage
manifests, PDF-ROM exact source and object manifests, ANN states/checkpoints,
multimedia frame tensors and code generation artifacts. Each requires a
separate adapter and conformance suite. A serialized checkpoint may be split
by its engine into independently versioned bounded streams; the codec itself
does not implement distributed sharding or cloud orchestration.

## Limits and evidence

4 MiB per state, 64 MiB GIF file, 1200 records. All are physical bounds.
The codec neither visits the entire logical geometry nor accelerates arbitrary
dense operations. It uses a strict GIF subset rather than a general GIF decoder.
Replay clock and execution clock remain separate; GIF delays are 20 ms.
The generic codec is a Python reference implementation, not native C++ SIMD,
not a trained ANN, and not a live 120 Hz scheduler.

Local verification of the module: three unit tests passed. A 3,461,746-byte
checkpoint from the 4,096-engine swarm was packed and restored exactly.
Three snapshots (original checkpoint, synthetic two-byte modification, original)
produced a 3,475,805-byte GIF versus 10,385,238 bytes of repeated raw snapshots.
All three were reconstructed exactly and Pillow opened all three visual frames.
The synthetic byte changes are not asserted to be valid swarm transitions.
Cross-repository CI, application adapter migration, trusted signing, native
swarm container decoder integration and deployment remain separate gates.
