# JXEX1 — InwardCore1M exabit file data plane

Build on Linux/POSIX with C++20, OpenSSL and zlib:

    g++ -O3 -std=c++20 -Wall -Wextra -Wpedantic runtimes/exabit/exabit.cpp -lcrypto -lz -o exabit
    ./exabit selftest
    PYTHONPATH=src python -m jarvisx.exabit_runtime --engine ./exabit encode input.bin output.jxex
    PYTHONPATH=src python -m jarvisx.exabit_runtime --engine ./exabit decode output.jxex restored.bin

ADR-016/017 adapter, not replacement of the VM or a full migration of all authority namespaces.
The source file is authoritative world data; 32^3-bit shards map into the 1,000,000^3 logical bit domain; Morton60
addresses identify shard origins and lanes. No dense allocation. The local causal perceptron learns from
previously decoded bits and resets per shard. Residual GF shears are reversible. RAW, DEFLATE, and ANN+GF+DEFLATE
compete on payload length; the winning candidate must reconstruct exactly. File bytes remain opaque.
The original six-neighbor float manifold is a separate reference diagnostic, not the archive predictor.

Format: 8-byte JXEX1 magic (three NUL bytes), uint64 little-endian source length; then sequential records
(origin Morton uint64, mode uint64, payload length uint64, raw SHA-256 32 bytes, payload).
Modes 0/1/2 = RAW/DEFLATE/ANN-GF-DEFLATE. No external mask or model checkpoint is required.
Each record adds 56 bytes; incompressible input can grow. No authenticated integrity or encryption.

The Python adapter snapshots bounded input, stages candidate, independently decodes an encoded candidate,
compares hashes, and emits JSON evidence before publishing via same-filesystem rename. Default bound 64 MiB,
300-second timeout per invocation. Single-writer use only; no fsync crash durability or multi-domain journal.
External correspondence is not applicable. The adapter is opt-in; main VM, service and ISA remain unchanged.
Local tests: 100000 Morton roundtrips; 1000 explicit ANN/GF/codec roundtrips; seven file fixtures; five malformed
archives rejected without output modification. Neural codec did not beat RAW/DEFLATE on those fixtures.
