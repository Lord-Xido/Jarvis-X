# DMIVC/1 shadow profile — integration candidate

See docs/adr/0039-dmivc-omega3-consolidation.md. This is an executable adapter for the separately built DMIVC C++17 interpreter, not a native interpreter replacement. It creates no live transactions and has no network interface.

From this directory:
    python -m unittest -v test_profile

For the actual v1.0 native demo, supply absolute paths to the trusted local binary and initial machine image:
    DMIVC_EXE=/path/to/dmivc DMIVC_IMAGE=/path/to/computer.bin python -m unittest -v test_profile

Repository-only tests verify structural fixtures and scalar arithmetic. Native demo test checks the known result, sparse far-corner value, ANN epoch and replay. Local run against original package: all three tests passed on 2026-12-13. The native fixture is not bundled in this PR. No claims of sandboxing: subprocess timeout and output limits are not OS resource isolation. Use only a trusted interpreter and authorized input, never expose as a public endpoint. Independent nested ANN/codec conformance and live coordinator integration remain blockers. Checkpoint digest is not a signature.

## System-wide migration map

| Surface | Existing source of authority | DMIVC role / migration gate |
|---|---|---|
| CodexVM | src/jarvisx | Retain canonical ISA; translate supported instructions explicitly and differential-test |
| Native codegen / typed IR | cpp_runtime/dm3d_* | Versioned lowering, reject unsupported operations |
| Geometry / source / document / media codecs | cpp_runtime and reference/dm3d_env1 | Preserve byte formats, independently compare exact reconstruction |
| Neural operators | cpp_runtime/omega3_neural_operator_v5 and existing ANN profiles | Shadow candidate, independent task metric and decoder validation |
| Dr Moagi OS / intent / policy | existing typed control plane | Plan permissions separate from capability; no new authority |
| Persistence | reference/canonical_shadow_tx | Future adapter: stage, parent CAS, approval, durable receipt; no change to coordinator now |
| Cloud | cloud_runtime/unified_verified_v1 and other cloud profiles | Future worker boundary: authenticated job, resource quota, idempotency and recovery |
| GUI and multimedia | apps and existing renderer engines | Read-only state projections, distinguish logical and measured rates |
| CI and release | existing governance | Synthetic tests now; native portable builds, fuzz and review before promotion |

No existing engine, model, schema, release, main branch or deployment is modified. This first increment is intentionally additive, not a whole-repository runtime migration.
