# JARVIS-X Ω³ — inward verification

The independent Python oracle verifies the 1,000,000-instruction C++ program without calling its C++ `apply` function.

## Run
```bash
g++ -std=c++17 -O2 million_instruction_vm.cpp -o million_vm
python3 verification/million_vm_inward_oracle.py million_instruction_vm.cpp ./million_vm
g++ -std=c++17 -O2 engine.cpp -lz -lcrypto -o engine
./engine selftest
```

The source files `million_instruction_vm.cpp` and `engine.cpp` must be supplied from the generated million-line archive; this pull request does **not** add the 37 MB source or claim it already exists in the repository.

## Local evidence (2026-12-31)
- 1,000,000 entries independently interpreted: state 10469318036826752937.
- Source SHA-256: 7b09e7eac714addb6bd9040fadd339a35d4c022a1ac9a223bb2e6b53bf2816e0.
- C++ execution matched the Python oracle.
- Codec: 180,000-byte and independent 131,071-byte exact round trips.
- 1,000 inward VM iterations.
- 12-step sparse swarm; deliberate fault caused one rollback.
- Corrupted archive rejected.

These tests establish bounded deterministic correctness for the tested workloads, **not** neural learning, arbitrary C++ interpretation, full cloud deployment or mathematical correctness of all possible states. GitHub CI has not been run for this new PR.
