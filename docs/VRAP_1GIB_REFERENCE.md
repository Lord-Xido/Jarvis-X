# VRAP-1GiB bounded reference

Binary axis: 2^33 bits. Logical volume: 2^99 bit positions, or 2^96 bytes (64 RiB); not allocated. A concatenated 99-bit address uses a 64-bit low word and 35 high bits. Each resident 1 KiB record corresponds to 16 x 16 x 32 bits. The resident toroidal tile is 128 x 128 x 64 records, i.e. 2048^3 bits, exactly 1 GiB. It uses three additional 1 MiB arrays for current and candidate summaries and contexts, rather than duplicating the whole tile. All round trips must pass before summary commit.

The implementation extends the fixed integer pairwise predictor, six-neighbor context and XOR residual/raw fallback of the 1 MiB reference. Bytecode/model regions are reserved, not executed. Input payload is static; summaries evolve. Local wrap is not intertile transport. There is no trained model, physical EM signaling or authentication.

Build (requires more than 1 GiB free RAM):

    g++ -std=c++17 -O3 -Wall -Wextra -pedantic examples/jx_vrap_1gib.cpp -o /tmp/jx_vrap_1gib
    /tmp/jx_vrap_1gib

Local reference receipt:

    PASS: tile_bytes=1073741824 updates=2097152 raw_packets=1081344 payload_bytes=439353344 baseline_bytes=536870912 malformed_rejected=1

Two actual complete sweeps; 100,002 address round trips and invalid high-word rejection. The synthetic input fixture yields 93 MiB payload savings (18.1640625%), excluding metadata. Local optimized build elapsed 1.69 s including allocation and initialization, peak RSS 1,053,312 KiB. Separate UBSan run passed. Timing is environment-specific, not a GPU/network benchmark. The entire global volume was not traversed. GitHub CI has not been verified.
