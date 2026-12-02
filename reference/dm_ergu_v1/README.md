# Dr Moagi Elementary Recursive Geometric Computational Unit — DM-ERGU μΩ³ v1.0

User-designated canonical specification, 2026-12-02. Attribution: Matladi Maxwell Moagi (Lord-Xido). Parent: DM-RGCO Ω³ / Jarvis-X. This is a geometry/backend profile under [ADR-016](../../docs/adr/0016-canonical-typed-state-transaction-and-geometry-profiles.md) and [ADR-017](../../docs/adr/0017-dr-moagi-operational-autoencoding-equation.md), not a replacement for the canonical state or ISA.

## Geometry and invariants

Decimal parent side N=10^9; partition each axis into 100 segments of length L=10^7. Exactly 10^6 elementary units, each with 10^21 logical sites, total 10^27. For x=Lq+r, q in [0,100)^3, r in [0,L)^3, unit ID u=q_x+100q_y+10000q_z. Quotient/remainder yield an exact bijection. Global Morton addresses require 90 bits; local addresses require 72 bits; unused interleaved addresses are invalid. Parent torus wraps globally, not separately per unit. Cross-unit halo exchange must use authorized snapshots. Physical state is sparse, bounded and tiled. No dense allocation or million-fold execution is claimed.

## Functional equation

\[
\Gamma_{\mu,t+1}=\Pi_{\mathrm{Auth,CTR}}\left[
\mathcal U\circ\mathcal D_{3D}\circ\operatorname{Fix}^{(K)}_{\mathcal F_\Theta}\circ\mathcal O_\Theta\circ\mathcal E_{3D}(\Gamma_{\mu,t},U_t);\Gamma_{\mu,t}\right].
\]

Here Fix is a bounded iteration, not a universal convergence guarantee. Exact codec invariant: D(E(B))=B on the declared binary domain with all residuals and metadata retained. This does not imply reversibility of semantic computation or guaranteed compression.

Genome shorthand: X (world/spatial state), B (VM state and bytecode), Z (latent), R (residual), Θ (model), Ω (adaptive memory), Q (task queue), O (architecture policy), Λ (constraints). In executable adapters use ADR-016 typed namespaces; audit lineage is separate from adaptive memory. Candidate generation cannot change the trusted verifier, authorization or hard resource ceilings. Every touched authoritative namespace is committed atomically or restored.

Lifecycle: observe, map, encode, inward fold, plan, dispatch, compute, exchange authorized halos, decode, compare, stage optimization, verify, commit/rollback, journal and recur. Full functional self-similarity is a specification, not a claim that each site is an independent trained agent.

## Bounded reference

Run from repository root:

    python reference/dm_ergu_v1/ergu.py

The standard-library fixture materializes one 8^3 byte tile with local periodic boundaries for testing only. Morton-ordered hierarchical XOR uses strides 1,8,64 inward and reverses them outward. Candidate scalar policies a in {1,2,4} minimize exact integer squared error on a synthetic target; ties choose the smaller a. The update is round-half-up((6*x_i + sum(neighbors) + 6*a*u_i)/(6*(2+a))). A separate traversal checks the proposed state; a corrupted encoded candidate must be rejected. The prior immutable state is retained on failure. SHA-256 chain records old, candidate and committed state digests and policy/decision. It is a reproducibility receipt, not authenticated or durable storage.

Self-test covers 1000 sampled global partition and codec round trips, boundary examples, unique tile Morton coordinates, 1000 iterations, injected fault rejection and repeat execution. A real full bytecode interpreter, global Morton implementation, persistent multi-namespace transaction adapter, inter-unit halo exchange, trained multimodal ANN, cryptographic authentication and distributed execution remain future work. Do not claim production isolation, autonomous self-modification, AGI or verified hyperscale performance. Previous conversational receipts are not imported as empirical evidence.

## Integration acceptance

- Adopt the ADR-016 typed candidate-first contract and ADR-017 stage receipts.
- Verify global/local Morton mapping and reject padded coordinates.
- Test parent-wrap and cross-unit boundary exchanges against a monolithic oracle.
- Enforce independent authorization, task and resource budgets.
- Require exact codec recovery, fault injection, rollback and deterministic replay.
- Measure held-out workload quality, latency, memory, and communication against equivalent flat and hierarchical baselines.
