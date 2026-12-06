# JARVIS-X Ω³ — 80K³ Virtual Visual Intelligence Engine v1.0

C++17 reference implementation, with optional OpenMP ray projection. Synthetic immutable RGBA scene (sphere, box, torus, empty space) plus sparse mutable semantic confidence state. No dense volume allocation. N=80,000, N³=512 trillion logical voxels. Linear 49-bit address; 51-bit Morton address with invalid codes rejected. 16³ tile, 8 bytes/voxel (RGBA8 + four quantized recurrent class scores), 32 KiB per tile. Missing tiles use procedural RGBA and background-initialized scores. Arbitrary in-bounds voxels can be queried or activated; default eight tiles, cap 1,024 tiles. Six-neighbor stencil uses zero/background outside bounds; not toroidal. 112 trainable parameters (4→12→4 with biases), ReLU and softmax. Synthetic labels are generated from scene shapes; the ANN sees only RGBA, not shape labels or coordinates, so its task is color-coded class discrimination, not general geometry recognition. Training and evaluation sample distinct pseudorandom coordinate streams; repeated colors are expected. No external training data or sensors.

## Build and run
```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
OMP_NUM_THREADS=4 ./build/jx_vision --width 1920 --height 1080 --ticks 32 --out fullhd
./build/jx_vision --activate 10000 20000 30000 --query 79999 79999 79999 --out view
```
CLI: --width, --height (up to 9 million total pixels), --steps (2..2048 ray samples), --ticks (1..10000), --out prefix, --query x y z, repeated --activate x y z. Default 640x360, 160 steps, 8 ticks. Every run performs training, addressing checks, injected corruption rejection, and deterministic replay before rendering. Query displays direct ANN classification rather than recurrent state. Output: PPM RGB, semantic map, approximate depth, packed RGB24. Orthographic rays sample finite z positions and stop at first occupied sample; thin features can be missed. Projection retains synthetic geometry and uses ANN to classify visible samples; active tiles use recurrent scores, others use direct ANN. Scores are independently rounded, not guaranteed to sum to 255. Recurrent state uses 0.5 old + 0.4 ANN observation + 0.1 mean of six neighbors. RGBA geometry is immutable in this version. No physical panel or live camera driver, no GPU, no model persistence, no general object recognition, no hardware real-time guarantee. Tick loops are serial; projection parallelized. Payload memory excludes staged and residual copies, model, map overhead, output buffers. FNV digest is noncryptographic; XOR gate detects mismatched residual, not semantic error or coordinated corruption. Not a security boundary.

## Display handoff
The packed RGB24 projection can be passed to the earlier Universal Display Engine without ANN blending, e.g. `jx_display --width 1920 --height 1080 --frames 1 --input-rgb fullhd.rgb --blend 0 --raw-out handoff.rgb`. Actual byte-exact handoff tested with the previous C++ source, included in `display_backend/`. This is software framebuffer integration, not vehicle hardware access. PNGs are derived from generated PPM outputs. Logs show measured results on this host, not guaranteed throughput.

## Jarvis-X integration

This reference complements, rather than replaces, the existing Vision-ROM, sparse 3D AE/AD and framebuffer modules. Build independently as above or configure the parent cpp_runtime with -DJARVISX_BUILD_VISION80K=ON. The integrated CTest suite checks the volumetric engine, display core and byte-exact RGB24 handoff. The attached prior-run log is host-specific evidence, not a CI result. The display is an observable projection of the virtual neural space; it is not the authoritative VM state. No vehicle interface or host permissions are introduced.
