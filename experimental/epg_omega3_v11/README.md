# EPG Ω³ v1.1 — Ephemeral Programmable Goo

Canonical experimental baseline, 2026-12-16.

## Operational contract

- Logical torus (Z/1000Z)^3; 1,000,000,000 logical cells.
- Exact periodic quotient 20^3, lifted into 125,000 identical tiles; explicit 40^3 scalar reference.
- Synchronous six-neighbour updates modulo 65521. Input vector: center,+X,-X,+Y,-Y,+Z,-Z,17+t. Mode: (u0+u1+u4+t)&3.
- Four fixed MAC rules; ephemeral 16-bit instructions [coefficient8,index8].
- Spatial encoding E(x,y,z)=(x+y,y+z,x+y+z) mod 1000, inverse D(a,b,c)=(c-b,a+b-c,c-a) mod 1000; 30-bit Morton.
- Execute temporary bytecode and fused arithmetic independently; compare both against scalar reference before committing the faster measured valid candidate. Programs expire after evaluation.
- Preserve accepted state; reject discrepancies; no automatic production changes or authority expansion.

## Reproduce

```sh
cd experimental/epg_omega3_v11
sh verify.sh
```

The historical run is preserved verbatim in epg_omega3_v11_results.txt. Wall times and strategy wins are nondeterministic; neither is a conformance requirement. Expected final probe: 15787; 8064 coordinate round trips; 4 rule round trips; 1536000 reference comparisons; 8114000000 logical mode changes; injected fault produces 8 mismatches.

## Boundaries

The billion-cell representation is exact only for the specified periodic input and translation-invariant update. Each strategy physically evaluates 96,000 representative updates during the 12 epochs; the 12 billion figure counts equivalent logical updates, not independent operations. The verification counter counts joint state/mode comparisons. Spatial bijection is not a proof of reversible state transitions. The implementation is single-threaded and selects two predefined execution strategies using noisy single-epoch timings; no trained ANN, novel-rule synthesis, distributed physical computation, or universal speedup is established. The CTR check is a local experimental acceptance gate, not a cryptographic production authority boundary.

Source SHA-256: 2f3648e6a4a2ad7bb67e940d5205d551b5531a8ee2f4a739bc5fb64516178b86
Historical results SHA-256: aaf1e72da8759be81f417a5890e90fe533a00e87e592349c0114529e77e6da3c
