# JARVIS-X Ω³ — Electromagnetic verification v2.0

Bounded numerical research reference; not a production VM or physical photonic accelerator.

## Reproduce

From the repository root, use Python 3 and NumPy:
```sh
python -m pip install numpy
python engines/omega3_electromagnetic_v2/jarvis_x_em_verification.py
python engines/omega3_electromagnetic_v2/check_reference.py
```

## Mathematical contract

S = 10^24; K = (S^(S^S))^S = 10^(24 S^(S+1)).
For n = 10^9, P(x,y,z) = (y,z,x+1) mod n, P^3 translates all coordinates by one, and P^(3n) = I. As 10^a is divisible by n and congruent to 1 modulo 3 for a >= 9, K and K^3 are both congruent to n modulo 3n. P^K and P^(K^3) therefore equal P^n, whose inverse is P^(2n). This only fast-forwards the specified permutation, not intervening arbitrary computation.

The field reference uses normalized units, a periodic 8^3 grid, staggered forward/backward curls, dt=0.3, 12 time steps, unit permeability, zero conductivity, four initial displacement modes and five electric-field probes. Four region permittivities are constrained to [1,3]. It fits a 5x4 finite-time transfer matrix to a target from the same solver using finite-difference gradients and backtracking. This is a time-domain response map, not a measured frequency-domain scattering matrix.

## Reproduced locally

Python/NumPy reference with NumPy 2.3.5:
- 60 explicit permutation comparisons and inverse recoveries.
- 16 ideal binary phase words decoded and sparse logical address round trips.
- 50 accepted optimization updates; loss 0.5535825611549752 -> 2.3880636301789214e-06.
- Superposition max absolute residual 9.71445146547012e-17.
- Divergence D and H residuals 6.245004513516506e-17 and 4.336808689942018e-17.
- Relative endpoint discrete energy drift 0.0; relative holdout target error 0.0016683935340540217.

Source SHA-256: 112edf18c9e976cc38fd5594d123289c401ef93b7f098c3649f11622d636de39.

## Boundaries

The reference is a finite numerical test, not independent Maxwell validation. No physical speedup, exhaustive tower-scale iteration, noise robustness, general intelligence, full adjoint solver or production C++ VM is claimed. The geometric codec and field response are exercised separately; end-to-end VM integration remains future engineering work. Geometry encoding is not cryptographic encryption. Existing runtime and authority boundaries are unchanged.
