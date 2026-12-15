# JARVIS-X Ω³ — native 3D (1000 GB)³ sparse emulator
Research experiment, 2026-12-15. Dr Moagi research programme.

- Decimal axis L = 10^12, one logical byte per voxel, V = (Z/LZ)^3.
- Capacity 10^36 logical bytes, not allocated. 120-bit Morton addressing, 64-bit packed words.
- A = [[1,1,0],[1,2,1],[1,2,2]], determinant 1; A^-1 = [[2,-2,1],[-1,2,-1],[0,-1,1]].
- F = A^(L^3) mod L; inverse via binary exponentiation (120 exponent bits, not 10^36 independent operations).
- Productive computation C(v) = 3v mod 256; C^-1(v) = 171v mod 256.
- Sparse multiplex, compute, pack, rotate/XOR encode, serialize, deserialize, decode, inverse multiplex, independently check computed output, recover original and compare exact state and SHA-256.
- O3VM binary format: little endian magic and uint64 count; sorted records of 15-byte Morton key and uint64 encoded word. Preserve encoded zero records.

## Reproduce
Python 3.10+, standard library only.

```sh
python experiments/omega3_1000gb/jarvis_omega3_1000gb.py --voxels 128 --faults 16 --outdir /tmp/omega3-smoke
python experiments/omega3_1000gb/jarvis_omega3_1000gb.py --voxels 4096 --faults 256 --outdir /tmp/omega3-full
```

The checked-in report records a local full experiment: 4096 active voxels, 512 exhaustive small-grid points, 10000 full-modulus samples, 256 injected payload bit faults detected, 3 malformed payloads rejected, zero productive and inward residuals. A subsequent local smoke run with 128 voxels and 16 faults also passed. Wall time is environment dependent. The generated binary is reproducible rather than checked in; original full-state binary SHA-256: 3476458832055382b9d02874414e4447a6976dfbfc9f5eecf2c0122add3ed048.

## Limitations
No dense hypervolume, independent execution of all logical iterations, general-purpose ISA, parallel performance claim, or production readiness. Deterministic rotate/XOR is not encryption, and unkeyed hash equality is not authentication. Tested bit faults are not comprehensive adversarial testing. Current packing is sparse and nonlocal multiplexing can expand record counts. No changes to existing runtimes or CI configuration.
