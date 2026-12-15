# DM3D 3D C++ Code-Generation Runtime

Closed-loop C++ autotuning/code-generation subsystem for Jarvis-X.

## Operational loop

`3D genome -> decode -> execute -> verify -> benchmark -> select -> inward fold + mutation -> emit C++ -> compile -> execute -> verify full output tensor`

The program genome lives on `G = Z8 x Z8 x Z12`. Genome coordinates decode into 3D tile dimensions, X-unroll depth, traversal order, and toroidal boundary strategy. Only candidates within the numerical verification tolerance are eligible for performance selection.

## Build

```bash
cmake -S cpp_runtime/dm3d_codegen -B build/dm3d_codegen
cmake --build build/dm3d_codegen --config Release
```

## Run

```bash
./build/dm3d_codegen/dm3d_codegen 8 12 48 build/dm3d_codegen/generated/best_kernel.cpp
```

The host emits the winning standalone C++ kernel, compiles it with `g++` (required on PATH), runs it using structured subprocess arguments, and independently compares the complete native float32 output tensor against the scalar reference. It returns non-zero on compile, execution or verification failure. The output path must end in `.cpp`; the adjacent `.cpp.tensor.bin` is native-endian verification evidence. The compiler and generated executable inherit host permissions; this is not a sandbox. Generated files are candidate artifacts, not automatically deployed or atomically promoted.

## Verification invariant

`||K_theta(X) - K_ref(X)||_inf <= epsilon`

Every value must be finite and every candidate must meet the tolerance. All-invalid populations fail closed. Timing fitness uses the median of three valid timings by default, not the minimum. Performance is hardware/compiler dependent; semantic verification is the hard constraint. Full-tensor verification establishes agreement for the exercised input, not universal equivalence.

Run regression tests after building:

```sh
ctest --test-dir build/dm3d_codegen -C Release --output-on-failure
```

The finite-value regression checks NaN, infinity and dimension mismatch. The generated-tensor smoke test exercises a path containing spaces and the full compile/run/verify cycle when `g++` is available. No 1,000× speedup is claimed.

## Next extension

Replace the compact kernel genome with a typed 3D IR supporting nodes such as `ENCODE`, `CONV3D`, `MATMUL`, `ATTENTION`, `FFT`, `DMA`, `REDUCE`, `DECODE`, and `FIX_POINT` while retaining the same verify-before-select loop.
