# Dr Moagi's Cognitive Engine — DMC Omega3 v1.0

Bounded C++17 reference implementation, attributed to Dr. Matladi Maxwell Moagi, with AI-assisted implementation. No external C++ libraries.

## Build and verify

From this directory:
```sh
g++ -std=c++17 -O2 -Wall -Wextra dmc_omega3.cpp -o /tmp/dmc
/tmp/dmc
/tmp/dmc --task 92821 0 511
g++ -std=c++17 -O2 -Wall -Wextra jx_omega3_vm.cpp -o /tmp/jx_vm
/tmp/jx_vm
```

Task indices: i=x+8*y+64*z; 0..511. Seed generates a deterministic world. Test worlds include a deliberately opened feasible corridor; CLI worlds are not carved.

## Operational contract

Perceive -> encode -> plan -> independently verify -> select -> compile bytecode -> execute -> verify VM state -> learn -> encode/decode -> commit or reject.

Dijkstra and A* both run on an 8^3 active region; a separate wavefront oracle verifies shortest authorized paths. The selection score includes actual and predicted expansions. An integer exponentially weighted moving average updates predictions. The inherited 20-opcode VM has 16 64-bit registers, sparse spatial memory, and reversible 512-byte XOR tiles.

The address descriptor uses N=10^6, K=18,000,000 and a logical space of 10^324,000,000 word positions. The exact iteration descriptor T=10^6,000,000,000,000 applies only to supported independent arithmetic register kernels; cognitive episodes execute explicitly.

## Limits

The cognitive snapshot is checked against trusted in-memory reference bytes. Authorization is a local boolean/voxel policy, not identity authentication. No durable transaction store, cryptographic integrity, trained ANN, native C++ synthesis, AGI, or physical 3D chip is claimed. Both candidates and the oracle are executed, so planner selection does not establish an end-to-end speedup. Not for safety-critical use.

The package is isolated from other runtimes; see verification.txt for the local rebuild results.
