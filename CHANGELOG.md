# Changelog

All notable user-visible changes to Jarvis-X will be documented here.

The project follows semantic versioning where practical during alpha development.

## [Unreleased]

### Added

- [Experimental Ω³ PDF codec](experimental/omega3_pdf_codec/) with C++17 PDF recovery, a bounded 3D raster cache and tests for deterministic replay and rejected writes.
- [360D catechistic ANN experiment](experimental/catechism360/) with a C++17 tutor, independent policy replay and checks against the v2 snapshots.
- dependency-free 80K-pixel inward graphics ANN C++ reference with an exact `400 x 200` framebuffer, `16^3 x 8` recurrent neural field, residual backprojection, transactional same-frame parameter verification, JSON receipts, CTest gates and GCC/Clang/sanitizer CI;
- bounded C++17 million-pathway self-verifying inward reference with aligned heap
  SoA storage, optional OpenMP, independent numerical audits, convergence-gated
  pruning, JSON receipts and regression/CLI checks;

- Hyperscale Geometric VM browser demonstration with a seeded 64,000-particle shell, elapsed-time contraction, measured local telemetry, touch/keyboard controls and offline Canvas fallback;
- verifiable JSON-native Omega ledger entries;
- atomic persistent-ledger writes;
- deterministic clock injection for replay fixtures;
- explicit VM lifecycle and bytecode validation;
- expanded VM and ledger regression tests;
- enforced CI quality, test and dependency-audit jobs;
- architecture, project-status, roadmap, governance, security and contribution documents;
- repository templates, ownership, dependency automation and citation metadata;
- dependency-free C++17 processor laboratory with a sparse virtual `8192³` lattice;
- signed 3-bit feature encoding, sparse scatter/diffusion, decoding and residual correction;
- bounded deterministic genome and bytecode-schedule candidate evaluation;
- atomic genome, ROM and evolution-journal checkpoints;
- cross-platform GCC, Clang sanitizer and MSVC validation;
- dependency-free periodic fractional 3D smoothing reference;
- public forward/inverse 3D DFT and periodic Laplacian spectral primitives;
- analytic constant-forcing updates for `du/dt = -D(-Delta)^alpha u + Omega`;
- `2×2×2` restriction, prolongation and coarse-to-fine fusion;
- ordered mechanistic traces, mass drift, gradient energy, residual and convergence telemetry;
- independent direct-DFT, spatial-stencil and semigroup validation tests;
- dependency-free `10 x 10 x 10` inward-4D graph autoencoder reference;
- exact 2,700-edge open-cube and 3,000-edge fully wrapped topology contracts;
- analytic tied-edge gradients with central finite-difference verification;
- transactional non-regressing adaptation and connectivity-preserving pruning;
- machine-readable arithmetic telemetry and a bounded command-line example;
- self-referential PyTorch/Inductor 3D implicit-field example with normalized execution telemetry;
- bounded measurement-driven runtime autotuning kept separate from differentiable geometry learning;
- vectorized `N x 3` Phase3D runtime with true two-parameter torus initialization and relativistic momentum integration;
- dimensionally explicit central potential, shell/energy telemetry, and measured node-update throughput;
- end-to-end Phase3D-to-implicit-field runtime with semantic, memory-budget, and minimum-throughput-improvement promotion gates;
- interactive DM-vΩΞ⁺ Total Permeation 3D browser HUD with measured local render telemetry and an explicit external Phase3D telemetry bridge.
- bounded `10^12 × 10^12 × 10^12` kinetic hyper-swarm reference with sparse active topology, explicit cognitive/consensus/projection velocity receipts, manifold closure, bounded Ω memory and deterministic tests;

### Changed

- ordinary VM runs use an in-memory journal unless persistence is explicitly requested;
- reflex stabilization is opt-in so ordinary assembly semantics remain authoritative;
- packaging metadata is authoritative in `pyproject.toml`;
- supported Python versions begin at Python 3.10;
- CI uses current Node 24-compatible major versions of core actions;
- project documentation distinguishes stable code, reference laboratories, numerical references, integration candidates, demonstrations and specifications;
- C++ candidate selection excludes wall-clock latency from both fitness and equal-fitness tie handling;
- C++ checkpoint loading requires all versioned fields and a matching deterministic fingerprint;
- fractional smoothing documentation states dense storage and separable `O(N⁴)` cost for cubic grids explicitly.

### Fixed

- raw `bytes` objects in ledger entries were not JSON serializable;
- pytest used the invalid coverage reporter `term-local`;
- tests could create or mutate an `omega_ledger.json` file in the working directory;
- VM loading accepted empty and non-64-bit programs;
- invalid instruction-pointer states were not rejected explicitly;
- negative C++ genome mutations could wrap unsigned fields to their maximum bounds;
- the earlier C++ direct-build documentation referenced a nonexistent source file;
- C++ ROM and CSV state writes could leave partial output after interruption;
- the earlier fractional branch exposed a dead `_dft3` helper that always raised instead of a testable spectral API.

## [0.1.0] — Initial alpha

### Added

- Jarvis-X Python package and CLI entry point;
- assembly parser, assembler, decoder, registers and minimal VM executor;
- policy, sandbox, trace, reflex and ledger components;
- FastAPI and Uvicorn integration dependencies;
- sparse fractal-octree reference implementation;
- Hugging Face model configuration and safetensors export utilities;
- foundational Dr Moagi and reality-grounded architecture documents.

[Unreleased]: https://github.com/Lord-Xido/Jarvis-X/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Lord-Xido/Jarvis-X/releases/tag/v0.1.0
