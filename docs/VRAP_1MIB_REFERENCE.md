# VRAP-1MiB — bounded volumetric recursive ANN reference

Extends the 1 KiB primitive to a binary 1 MiB axis (2^23 bit positions), yielding a logical torus of 2^69 bits, equivalent to 2^66 bytes (64 EiB). This is not allocated storage. The concatenated 69-bit address is represented by a 64-bit low word plus five high bits.

Each 1 KiB core occupies a conceptual 16 x 16 x 32 bit block. A resident 16 x 8 x 8 core tile therefore corresponds to a 256 x 128 x 256 bit volume and stores exactly 1 MiB of core records. The logical volume contains 2^56 cores or 2^46 such macrotiles. The standalone reference allocates two 1 MiB buffers plus transient scratch for synchronous commit. The tile wraps locally; intertile routing is not implemented.

Per core: 128 B control, 256 B reserved bytecode, 256 B reserved neural parameters, 256 B input, 128 B metadata. The fixed 8->4->8 integer predictor is compiled in, not interpreted from bytecode or trained. For each pair (a,b), z=floor((a+b)/2); reconstruction predicts floor((3*z+context+2)/4) for both bytes. Context is the mean of six previous-generation neighbor summaries. XOR correction makes reconstruction exact when packet and context match. A packet contains 128 latent bytes, 32 bitmap bytes, and one nonzero residual byte per marked position, or falls back to 256 raw bytes. Mode, length and context are separate metadata. No cryptographic integrity or physical electromagnetic signalling is implemented.

Run from the repository root:

    g++ -std=c++17 -O2 -Wall -Wextra -pedantic examples/jx_vrap_1mib.cpp -o /tmp/jx_vrap
    /tmp/jx_vrap

Expected deterministic receipt for the built-in fixture:

    PASS: tile_bytes=1048576 updates=16384 raw_packets=10240 payload_bytes=3604480 baseline_bytes=4194304 malformed_rejected=1

This is 16 actual synchronous sweeps, 6,144 compressed packets and 14.0625% payload-only reduction on a synthetic spatially correlated fixture. Headers, transport, external storage, training and GPU throughput are excluded. The test compares each decoded payload to the original before swapping state buffers. Only summaries evolve; the input fixture remains fixed. Address checks cover two coordinate triples, not exhaustive enumeration. Malformed length rejection is not authentication.

The future full programmable ISA, trained ANN, intertile transport, model versioning, checksummed packets and scalability benchmarks are outside this reference.
