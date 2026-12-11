# JARVIS-X Ω³ — Nanosecond Temporal-Geometric Computational Primitive v1.0

Date: 2026-12-11. User-originated JARVIS-X research programme of Dr. Matladi Maxwell Moagi; AI-assisted formulation and implementation. Status: canonical proposed architecture, with locally verified reference simulation. This record is not a patent filing or determination of novelty, ownership, or physical hardware performance.

## Exact temporal geometry
One nanosecond = 10^-9 s = 1000 ps = 10^6 fs = 10^9 as. Let k be an integer in [0,1000]. Physical model time t(k)=k*10^-12 s. There are 1000 intervals and 1001 boundary states. In vacuum c=299792458 m/s = 299792458 pm/ps. Choose unit vector (2,1,2)/3; its squared norm is 1. Let C=299792458 and Q(k)=(2*C*k,C*k,2*C*k), exact signed 64-bit coordinate numerators in units of 1/3 pm. Physical position P(k)=Q(k)/3 pm. Displacement norm is C*k pm. At k=1000 the norm is 299.792458 mm.

Q(k+1)=Q(k)+Q(1); Q(0)=0; Q(k)=k*Q(1). Direct evaluation is equivalent to sequential recurrence for this constant-velocity model. Fixed-width evaluation is O(1) for this bounded domain; arbitrary nonlinear ANN transitions are not entitled to this shortcut.

## Reference C++17 integer kernel
```cpp
#include <cstdint>
#include <stdexcept>
using I = std::int64_t;
constexpr I C = 299792458;
constexpr int T = 1000;
struct P3 { I x,y,z; };
constexpr P3 state(int k) {
    return {2*C*k,C*k,2*C*k};
}
constexpr P3 step(P3 p) {
    return {p.x+2*C,p.y+C,p.z+2*C};
}
constexpr bool equal(P3 a,P3 b) {
    return a.x==b.x && a.y==b.y && a.z==b.z;
}
int main() {
    static_assert(2*2+1+2*2==9);
    P3 p=state(0);
    for(int k=0;k<T;++k) {
        p=step(p);
        if(!equal(p,state(k+1))) return 1;
    }
    return equal(p,{599584916000LL,299792458000LL,599584916000LL})?0:2;
}
```
Inputs outside the stated domain require rejection or separately checked arithmetic.

## Pixel and binary mapping
Normalize each numerator by 900000000000 (3 times the 300 mm cube side in pm). Let the normalized coordinates be x,y,z. Projection: u=round(68+265*x+95*y); v=round(242-58*x+38*y-166*z). Rasterize an indexed 480 x 320 canvas. Sample k=0,10,...,1000 (101 frames). Serialize GIF89a, global palette, LZW with clear codes before exceeding 9-bit code width, looping application extension and trailer. Each frame has a 2-centisecond delay: 2020 ms total nominal playback, not physical execution time. GIF delay granularity is 10 ms. The sampled interval is 10 ps. The original AI storyboard was incorrectly labelled at intermediate times and is not the reference.

## Reproducible local evidence
The full original C++17 GIF program was rebuilt with g++ -std=c++17 -O3 and run locally on 2026-12-11. Its check reported 1000/1000 adjacent transitions. Independent Pillow decoding loaded every one of 101 frames at 480 x 320, all 20 ms duration, total 2020 ms. The regenerated GIF SHA-256 matched the original byte for byte by digest:
- nanosecond_3d.cpp (6188 bytes): 6471fd3ddea478abfe6d621cb629660c12282d3093a4fb4dc61720b1c97f7f28
- nanosecond_3d.gif (656275 bytes): 3a2a6177e0c3710ebef8a5ef7d95d943af943464e38587fdf9d62edc61bf7d4b

These hashes identify the local reference artifacts; inclusion of this specification does not itself upload those exact files. Full decode is a format check, not an independent physical measurement or exhaustive semantic pixel proof.

## Runtime integration contract
Logical spatial torus V=(Z/10^6 Z)^3 has 10^18 positions. A nonperiodic sequence of 1000 update intervals yields 10^21 logical spatiotemporal update positions and 1001 boundary states; the final boundary is not identified with the initial state. No dense allocation or physical execution of these positions is implied. Proposed transition: Psi_(k+1)=CTR(D_3D(F_Theta(E_3D(Psi_k)))). CTR must verify the candidate against defined invariants and authorization before atomic commit, otherwise preserve prior state and record failure. Exact fast-forward requires proof of equivalence for the selected operator and arithmetic; an ANN approximation cannot be described as exact without verification. Keep logical time, wall-clock runtime, and display playback time separate. No claim of nanosecond hardware latency, arbitrary ANN acceleration, or production integration is made.
