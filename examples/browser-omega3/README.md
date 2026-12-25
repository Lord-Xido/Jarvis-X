# JARVIS-X Ω³ browser emulator

Open `index.html` in a modern browser. No build or network dependencies.

This is a bounded demonstration of a virtual 1000³ address domain. Only a 3³–18³ active tile is instantiated. Each cell runs a fixed, shared, three-stage nonlinear transformation with six-neighbor toroidal coupling. Every candidate is validated before commit; the **Corrupt next proposal** checkbox tests rollback.

The `JX3D` codec supports exact round trips for inputs up to 25,000,000 bytes using run and literal packets. It does not guarantee compression. File input is treated as opaque bytes; no semantic audio/video/image inference is performed.

Use **Run to 1000** for 1,000 state transitions. This is **not** 1,000 optimizer iterations: there is no numerical objective or improving-only gate. The generated PNG is a deterministic 2D visualization of the lattice state.

## Manual smoke tests

1. Open the file; confirm 8³ active points and initial procedural PNG.
2. Press **Verify round trip**; expect PASS.
3. Select a small binary file; verify and download its `.jx3d` encoding.
4. Press **Step**; expect iteration 1 and commit 1.
5. Check **Corrupt next proposal**, then **Step**; expect rollback count +1, commit count unchanged.
6. Press **Run to 1000**; expect 1000 iterations and automatic stop.
7. Resize the active side; expect reset.
8. Save the generated PNG.

## Limitations

The emulator has not been independently browser-tested as part of this commit. It has no native C++, GPU backend, game physics, trained ANN, streaming TB codec, or semantic multimodal processing. Its camera supports pointer drag and wheel zoom, not pinch zoom.
