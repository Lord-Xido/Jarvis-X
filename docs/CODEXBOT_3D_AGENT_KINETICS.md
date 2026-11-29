# 3D agent-state kinetics — Codex-style reference

Status: bounded C++17 research subsystem; not OpenAI source, a trained LLM, or production code execution isolation.

## Geometry and operational semantics

Coordinates (x,y,z) denote agent, stage, correction attempt. Each axis has 21 bits; the 63-bit Morton address interleaves x_i, y_i, z_i at bit positions 3i, 3i+1, 3i+2. Address values with bit 63 set are rejected. The active volume is 5 x 8 x 2; only actual event cells are stored in a sparse map. The logical 2^63 positions are not allocated or processed simultaneously.

Stages: INGEST -> CONTEXT -> PLAN -> GENERATE -> POLICY -> EXECUTE -> VERIFY -> PUBLISH. Failed verification moves from (x,6,z) to (x,2,z+1) within a two-attempt bound. Policy denial bypasses execution and proceeds to rejection. Each agent reads a version-zero snapshot; publication is serial in agent order and requires a verified candidate and matching slot version. Stale proposals do not mutate the slot. This implements a narrow CTR-style contract, not full ADR-016/017 conformance.

The display projection on this active volume is u=116+135x+37y, v=464-25y-130z. The retry displacement is (-148,-30). Projection is a visualization, not a globally reversible 3D codec; the full Morton address is retained in each CSV row. No raster pixels themselves execute code.

## Reproduce

```sh
cmake -S cpp_runtime -B build -DJARVISX_BUILD_GL_VISUALIZER=OFF
cmake --build build --target jarvisx-codexbot3d
ctest --test-dir build -R codexbot3d-kinetics-regressions --output-on-failure
cd build/codexbot3d-smoke
# Run the built executable from this directory to capture the trace.
../jarvisx-codexbot3d > trace.txt
c++ -std=c++17 generated.cpp -o generated
./generated
```

The executable writes generated.cpp in its working directory and prints CSV event rows followed by two human-readable summary lines. On multi-config generators adjust the executable path/configuration. Use a dedicated working directory. The emitted program has three fixed functions and 195 assertions over [-32,32]; compile without NDEBUG for assertion checks.

## Evidence and boundaries

Local GCC execution of the extended source: 1,000 address tests plus bounds checks, 80 unique in-raster projections, 1,000 serial replays and parallel parity, 58 occupied cells, 264 candidate checks, 3 commits, 1 policy rejection, 1 stale rollback. Separately compiled generated C++ passed its assertions. CTest exercises the engine; external compilation of emitted code is the manual step above. The CSV order is logical, not wall-clock timing.

The proposal engine is a deterministic five-op expression ISA with a task-indexed repair stub; it does not call Codex or synthesize arbitrary C++. No claims of 1000x compute speed, trained intelligence, universal correctness, or autonomous repository modification follow. The 2D display is not a substitute for the execution trace. Future integration: typed candidate receipts and independent verification per ADR-016/017, pluggable authorized proposal adapter, bounded scheduling, and measured same-workload resource-normalized benchmarks.
