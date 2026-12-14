# ADR-0039: DMIVC Omega^3 consolidation profile

Status: Proposed (shadow integration candidate; maintainer review required)
Date: 2026-12-13
Attribution: Dr Matladi Maxwell Moagi; AI-assisted implementation.
Extends ADR-0016, ADR-0017 and ADR-0031; does not supersede their authority rules.

## Context
The locked DMIVC v1.0 design abstracts DMIVE and the 8192-pixel RGB engine into a programmable virtual computer. Jarvis-X already has a canonical CodexVM, typed authority domains, geometry profiles, shadow transactions, specialized native C++ codecs, and cloud adapters. Replacing these with a second authoritative monolith would violate governance and conflate incompatible formats.

## Decision
Adopt DMIVC/1 as a named candidate execution profile. Keep existing canonical VM, OS and control-plane authority. Promote no live state from this adapter. Preserve legacy geometry and binary versions; translate only with an explicit checked adapter. DMIVC state is (code, processor, geometry, sparse RAM, ANN, checkpoint). Map code/registers/PC/RAM to S_vm; coordinates/topology to S_spatial; ANN weights/residuals to S_adaptive; budgets/permissions to S_control; checkpoint identity and lineage to S_audit. General RAM and ANN residuals remain distinct namespaces. A program proposes a transition; it cannot grant itself permission.

Geometry: torus (Z/10^9 Z)^3; 10^27 logical positions, 30 bits per axis, 90-bit Morton stored as three little-endian uint32 limbs (top six bits zero). Valid decoded axes strictly below 10^9. Memory is zero-default sparse uint64, not allocated GB cubed. Source tiles are 8^3=512 bytes, RAW/RLE plus inverse Morton; partial tail unpermuted. 16 unsigned 64-bit registers. 12-byte instruction: OP8/A8/B8/C8/IMM64 little endian. Opcode numbers 0..19 in order LI MOV ADD SUB MUL DIV MOD XOR AND OR SHL LT JMP JNZ LOAD STORE RGB ANN CHECK HALT. Logical interval 1000 ns; active ANN 128x64x3, 9->6->3, six-neighbour fixed-point residual network. G = palette[(x+2y+z+t) mod 3], V = G XOR R. RGB at a selected phase uses current residual, not historic state. Native image magic DMIVC01!, nested DMIVE01 NUL. SHA-256 integrity is not authentication.

## Operational framework
Intent -> authorized typed plan -> bounded ISA candidate -> encode/decode -> applicable independent verification -> existing transaction authority -> explicit commit or rollback. Adaptive proposals may change weights or representation only within approved bounds; learned policies do not establish correctness. Code, compiler, permissions, keys, release channels and governance changes require separate explicit review. No automatic deployment or unrestricted source modification. No acceleration claim without matched workload measurements.

## Alternatives
1. Replace CodexVM and all engines: reject (incompatible semantics and authority).
2. Keep isolated demos: reject as long-term direction (duplicates contracts).
3. Versioned profile and shadow adapter: accept as proposed, incremental, reversible.

## Validation and migration
The new adapter independently checks outer image structure, geometry, checksums, bounded program and memory shape; native decoder checks nested details. It runs the supplied trusted local executable twice plus split replay, compares exact bytes, independently evaluates scalar-only arithmetic/RAM programs, and returns an immutable candidate and receipt, never a commit. Mixed RGB/ANN programs have no general independent oracle in this adapter. External evidence not applicable. Native source and image remain separate local artifacts; repository-only tests use synthetic structural fixtures, not a native runtime replacement. The original initial image SHA-256 was 6b0a3ed1ee873eefda6ad124a2674b4af0c0743feb39c0bdaeb27b37d25d644e.
See reference/dmivc_profile for commands. Migration phases: (1) shadow profile; (2) import and build native source and synthetic fixtures in CI; (3) independent ANN/codec differential oracle and malformed-image fuzzing; (4) typed DomainFrame and durable coordinator integration with stale-parent rejection; (5) authenticated cloud workers with budgets, isolation and recovery; (6) independently review, benchmark and promote only through maintainer-approved PR. Existing formats, deployment, credentials and main unchanged.
