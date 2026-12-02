# Unified runtime acceptance — 81-bit integration

Status: integration candidate, not a production runtime or new authority boundary.
Extends ADR-016/017/031/034 and SYSTEM_RUNTIME_FABRIC_UPGRADE.md.

The canonical control plane remains authoritative. The two native profiles are
separate bounded reference workloads, not a shared state machine:

| Profile | Scope | Verification |
|---|---|---|
| JXONNAT0001 / JXINNAT0001 | 512 procedural engines, 1200 frames | Native replay, independent Python authentication and exact JXSTATE0001 transition-record round trip |
| JX81OU00001 / JX81IN00001 | Two 512^3 active regions, four generations, 81-bit address domain | Full scalar oracle during emission, nested AEAD, exact reconstruction, independent-process native replay |

The 81-bit runtime source is the exact previously executed reference (Git blob
5ce0ed249934a3c42687e564242b32dcf12adf94). It uses a fixed 96-byte microprogram,
immutable context planes and frozen inactive halos. Tiles are independently
encoded, collectively authenticated. Existing wire formats are unchanged.

## Unified execution

On a 64-bit GCC/Clang host with OpenSSL >=1.1.1 and zlib >=1.2.9:

```sh
python -m pip install -e ".[test]"
cmake -S cpp_runtime -B build/cpp-runtime -DCMAKE_BUILD_TYPE=Release -DJARVISX_BUILD_HIERARCHICAL81=ON
cmake --build build/cpp-runtime --target jarvisx-hyper-online-gif-rom jarvisx-hierarchical81
jarvisx-operationalize unified --native build/cpp-runtime/jarvisx-hyper-online-gif-rom --hierarchical81 build/cpp-runtime/jarvisx-hierarchical81 --json
```

The command requires every existing Python smoke check and both native
conformance adapters. Each native process uses a temporary directory, random
ephemeral key, bounded archive and a 120-second subprocess timeout. The
hierarchical adapter validates the entire golden flip trajectory, scalar
mismatch count, expected microprogram bytes, negative-test receipts and a
separate process replay root. Only trusted locally built executables are valid;
this is not sandboxing or remote attestation.

The full system operational GitHub Actions gate explicitly builds both native
targets and invokes unified acceptance; the heavyweight 81-bit target is opt-in
for other builds. JSON is evidence only and grants no new VM authority. A failed
adapter makes the aggregate command unhealthy.

## Local evidence (fresh run)

- 81-bit: 268435456 active positions, 1073741824 updates, 32768 tile records,
  205450470 modifications, zero scalar mismatches. Archive 95630209 bytes.
  Final state SHA-256 a11594c73f6a1b88d5ec2f60e2d1347d28dfbb4af2c3b6c26209a1c34b7b9238.
  Full adapter generation and replay: 17.416 seconds.
- Previous temporal profile: 613888 transitions, 1200 records, 691200 raw
  bytes; native encrypted archive 900076 bytes, portable archive 871220 bytes.
  Final state SHA-256 89000b71492522666f9b49654ed358b03bd2009757ccf3c026eb8ae5ce682463.
  Adapter conformance 2.561 seconds.
- Existing focused Python interoperability suite: nine tests passed.
  Fresh repository-wide CI and package build must still complete.

## Explicit remaining boundaries

No common in-process VM ABI, arbitrary external bytecode, dynamic region
activation, learned ANN integration, per-tile encryption, full-domain physical
execution, production deployment or security certification is asserted.
The archive writer remains a demonstration writer; its in-memory commit is not
a crash-durable persistent transaction. Whole-archive freshness is unresolved.
The two native profiles cannot import one another's states. The common
operational report aggregates evidence, not neural state. Future persistence
must bind state, model, policy, program and lineage into a recoverable commit;
future adaptive and GPU/cloud backends must satisfy their own equivalence and
task-quality gates.
