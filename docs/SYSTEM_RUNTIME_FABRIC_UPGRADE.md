# System-wide runtime fabric upgrade

**Status:** integration candidate, pending repository-wide CI and review. Extends ADR-016, ADR-017, ADR-031 and ADR-034; does not replace them.

## Decision

Retain the canonical control plane and explicit authority. Treat geometry, numerical algorithms, neural models, multimedia codecs, code generators and native processors as bounded data-plane adapters. Distinguish four gates:

1. Admission: capability, policy, declared geometry and resource budget.
2. Candidate generation: operate on an isolated snapshot; record model, input and backend identity.
3. Verification: semantic/reference checks, exact reconstruction where declared lossless, authenticated memory, and explicit quality/error tolerances where lossy.
4. Promotion: only the canonical transaction owner may commit; record lineage and rollback on failure. Neither authentication nor a conformance receipt grants permission.

The shared evidence workflow is:
```text
typed request -> admission/budget -> staged backend candidate
 -> verify semantics and fidelity -> authenticated serialization
 -> exact decode -> authoritative commit/rollback -> evidence -> recur
```
Native GIF-ROM currently performs its own bounded online promotion. The bridge below verifies its complete trajectory; it does not import it as authoritative CodexVM state.

## Implemented upgrade

* Native C++17/OpenSSL engine: symbolic 3D modulus exponent 2,000,000,000,000, 512 active engines, fixed threshold neuron, 1,200 frames.
* Independent Python authenticated reader for JXONNAT0001/JXINNAT0001: bounded parsing, fixed frame count, monotonic nonce sequence, AES-GCM tags, frame indexes and inner hashes. No embedded code execution.
* Portable JXSTATE0001 translation: the recovered 576-byte transition records are encoded as opaque byte snapshots and checked byte-for-byte; these are NOT complete swarm states. Semantic reconstruction remains the native engine's responsibility.
* One command combines the existing Python VM/OS/API/Hyper3D/DM3D smoke evidence and mandatory native bridge. CI builds the named native target explicitly and installs OpenSSL Crypto, avoiding an optional-target skip being misinterpreted as full coverage.
* Conformance uses an ephemeral random 32-byte key and temporary directory; plaintext portable records remain in memory. The CLI executes an explicitly supplied trusted local executable, not a remote or uploaded binary. This is not a sandbox or process-isolation boundary.

```sh
python -m pip install -e ".[test]"
cmake -S cpp_runtime -B build/cpp-runtime -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp-runtime --target jarvisx-hyper-online-gif-rom
ctest --test-dir build/cpp-runtime -R hyper-online-gif-rom-regressions --output-on-failure
jarvisx-operationalize fabric --native build/cpp-runtime/jarvisx-hyper-online-gif-rom --json
# Native bridge only:
python -m jarvisx.runtime_fabric --native build/cpp-runtime/jarvisx-hyper-online-gif-rom
```

## Evidence and limits

Local focused tests: 9 passed. Fresh native generation, semantic replay, independent authenticated Python decoding and exact portable round trip: 2.665 s on the test host; 691,200 bytes across 1,200 transition records, 613,888 engine transitions. Encrypted native archive 900,076 bytes; portable archive 871,220 bytes (both include overhead; not compression of the entire virtual domain). Raw SHA-256 65edefd3f66322630d5cef1b8e7cf379ff0c1703bdd8f5b4695db5b1c11c178b. Final native state SHA-256 89000b71492522666f9b49654ed358b03bd2009757ccf3c026eb8ae5ce682463. Portable final record digest fb81991d60e159f4c1d694d329bc4551f333072c39e62e0af4e3b4bfbecafb9e. Native archive digest varies with fresh random salt/key. No live-display throughput claim.

The fabric receipt is a test result, not a signed authorization, an external trusted root, or production security certification. It does not protect against whole-archive replay, hostile executable resource exhaustion, or process compromise. It validates a fixed deterministic reference, not arbitrary neural evolution. Full system CI is pending.

## Migration matrix and next acceptance conditions

| Surface | Present boundary | Required next evidence |
|---|---|---|
| CodexVM / Dr Moagi OS | Existing canonical transaction and smoke checks | Typed cross-backend receipt and authority adapter, rollback across affected domains |
| DM3D ROM / Hyper3D / sparse fields | Existing bounded conformance | Explicit serializer and reversible cross-profile conversion tests |
| Native GIF-ROM | Implemented bridge on integration branch | CI green, review, crash-durable output and common VM ABI |
| Continuous NCA v2–v5 / adaptive engine selection | Prior bounded synthetic experiments, not this binary engine | Matched-budget independent validation, native model export and trained-model replay |
| Multimedia / PDF-ROM / FS3D | Format-specific research paths and specifications | Per-format exact byte or declared lossy quality gates, residual accounting |
| Code generation / self-hosting | Candidate-first specification | Bounded compilation, shadow execution and trusted verifier, no self-authorized promotion |
| GPU / cloud / distributed | Geometry and backend profiles | Resource quotas, deterministic or tolerance-defined equivalence, failure/recovery evidence |
| Browser / Java / .NET | Existing cross-language CI | Versioned shared receipt schema and backend-specific verification adapters |

Do not claim migration of every row simply because the system workflow now includes the native bridge. Full-domain coordinates, physical hyperdimensional execution, production deployment, trained intelligence and security certification remain separate milestones.
