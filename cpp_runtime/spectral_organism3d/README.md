# JARVIS-X spectral organism 3D (bounded research backend)

Reconstruction of the supplied incomplete spectral-geometric C++ fragment. Standalone, opt-in, not a replacement for the existing runtime.

## Build and test

    cmake -S cpp_runtime/spectral_organism3d -B build/spectral -DCMAKE_BUILD_TYPE=Release
    cmake --build build/spectral --parallel
    ctest --test-dir build/spectral --output-on-failure
    ./build/spectral/spectral_engine

Requires C++20 and OpenSSL. No external data or network access.

## Semantics

An 8^3 active lattice, 8 latent modes, 8192 trainable double weights. Gaussian-windowed cosine initialization, tanh encoder, softplus decoder. Previous accepted SHA-256 digest modulates the next input by a bounded harmonic multiplier. Conservative face fluxes implement inward upwind drift and diffusion with no-flux external boundaries. The CFL bound is checked; explicit grounding and a fixed one-voxel exclusion mask follow transport. Loss is mean squared error on both raw and corrected density plus latent L2 regularization. Analytic gradients include the transport adjoint and mask; backtracking compares candidate and original weights at the SAME frozen input. Candidate-first in-memory commit hashes the previous digest, tick, density, latent, weights, target and mask in little-endian double bit representation. A failed candidate leaves state unchanged.

## Local evidence (GCC 14.2, OpenSSL 3.5.7)

- Strict -O2 -std=c++20 -Wall -Wextra -Werror build passed.
- 32 sampled finite differences: max absolute discrepancy 8.27568134599e-11.
- Transport-only sum delta -2.77555756156e-17 on initial field.
- Injected forbidden voxel rollback passed.
- Two independent same-process 1000-step runs matched all state digests; 1000 accepted steps.
- Initial density MSE 0.0566257037314; final 0.0128729095545.
- Final audit digest 43b8170e6633cf817f25fe647d88bf09c1b3d7f32adc20ef7f11e4d7acdc8e2c.
- Standalone CMake/CTest passed locally.

## Boundaries

Synthetic fixed target; no physical sensor input, held-out generalization, BLAKE3, parallel/SIMD benchmark, sparse scheduler, lossless codec, persistent checkpoints, external audit anchoring, or proof of global contraction. SHA-256 replaces the invalid custom hash, not authenticated encryption. The digest is not a secret; replay is not cross-platform bit-exact evidence. Only per-step frozen-input loss is nonincreasing; across ticks MSE is not monotonic. Transport alone conserves mass, whereas grounding and projection need not. This is single-step differentiation, not backpropagation through time. Fixed mask is numerical policy, not a general ethical or authorization verifier. No claims about AGI or dense logical scale.
