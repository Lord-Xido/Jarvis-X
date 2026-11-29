# JARVIS-X — recursive 3D geometric mean-field autoencoder

User-supplied PyTorch research prototype, preserved without numerical or architectural modifications in `mean_field.py`. This is a separate floating-point experiment, not a replacement for the Omega1000 deterministic bytecode VM.

## Operational model

A 24^3 grid (13,824 density samples) represents [-1,1]^3. The analytic torus-shaped target is a synthetic reference, not measured external reality. A Conv3d encoder maps (1,1,24,24,24) to (1,8,6,6,6), a sigmoid-controlled scalar attenuates the latent tensor, and a ConvTranspose3d decoder reconstructs the density. The recursion applies inward radial advection, then blends with the normalized target density. Adam optimizes the sum of KL divergence and mean squared latent activation over six recursive steps per episode. Default run: 30 episodes, 180 recursive steps, 30 optimizer updates.

## Run

Use Python 3.9+ with NumPy and a compatible PyTorch installation. Select the appropriate CPU/CUDA PyTorch distribution for your environment.

```sh
python experimental/geometric_mean_field/mean_field.py
```

## Numerical review gates

- The current divergence stencil is centered differencing, not finite-volume upwind flux. Zeroing boundary divergence is not equivalent to enforcing zero normal face flux. Clamping and renormalizing enforce discrete total mass afterward but do not demonstrate conservative, positivity-preserving transport.
- A corrected finite-volume method should use shared face fluxes, zero boundary face flux, an explicit CFL bound and tests of pre-normalization mass and positivity. The current operator has no diffusion term; it is deterministic advection rather than a general Fokker–Planck solver.
- Gamma in (0,1) contracts the latent scaling operator alone. It does not prove a Banach contraction of the full encoder/decoder/advection/normalization map. Estimate or bound the entire map's Lipschitz constant in a declared norm.
- The KL-plus-latent-energy training objective has not been established as a Lyapunov functional. Measure per-step energy differences on frozen weights and independent initial conditions. Adam updates need not be monotone.
- The torus is directly supplied at each step with alpha=0.20, so compare against a target-mixing-only baseline and ablate the ANN, drift and latent attenuation. Inward drift toward the origin is not itself torus-seeking.
- Default grid size is compatible with the two stride-2 convolutions; arbitrary grid sizes not divisible by four can produce decoder shape mismatch. The discrete quadrature uses equally weighted endpoint samples rather than cell-centered volumes.
- Model initialization occurs before manual_seed is called in initial_chaotic_field; seed before model construction, record dtype/backend and use deterministic settings as appropriate.
- Final extracted field is from the last rollout before the final optimizer update; reevaluate frozen final weights. A percentile threshold identifies high-density samples, not proven convergence or an attractor.
- No lossless reconstruction, CTR rollback, continuum-limit proof, billion-scale population, or empirical reality grounding is demonstrated. No fresh execution or CI verification is included with this import.

Suggested validation: finite gradients, shape and mass checks, pre-normalization conservation, boundary flux, positivity, independent seed rollouts, fixed-point residual, energy trace, target-only baseline, and mesh refinement.
