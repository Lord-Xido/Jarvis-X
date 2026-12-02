# Hyperdimensional online GIF-ROM native runtime

## Scope
C++17/OpenSSL reference target `jarvisx-hyper-online-gif-rom`. The logical swarm is (Z/(10^2000000000000))^3, with 10^6000000000000 possible engine positions, and each procedural engine has (Z/10^12)^2 internal bit positions. Only the 8^3 active signed chart and frozen procedural halo are evaluated. The threshold neuron uses five local and six synchronous remote bits; no dense allocation, arbitrary full-domain addressing, or learned v5.0 neural optimisation is claimed.

## Build and run
OpenSSL Crypto development libraries (>=1.1.1) are required. The CMake target is enabled by default when found; disable with -DJARVISX_BUILD_HYPER_ONLINE_GIF_ROM=OFF. The existing GIF-ROM and JXSTATE0001 targets remain unchanged.

```sh
cmake -S cpp_runtime -B build
cmake --build build --target jarvisx-hyper-online-gif-rom
ctest --test-dir build -R hyper-online-gif-rom-regressions --output-on-failure
# Generate an external 32-byte key securely; never commit it.
openssl rand -out key.bin 32
# Use a new archive path, never the key path.
./build/jarvisx-hyper-online-gif-rom --emit native.gif key.bin
./build/jarvisx-hyper-online-gif-rom --verify native.gif key.bin
```

## Transaction
Stage all 512 candidates from immutable preceding state; encode 64-byte toggle bitmap and 512-byte activation vector in an inner GIF application extension; encrypt the inner GIF; construct and parse the outer application extension; authenticate and decode; compare the raw record against the staged result and independently reconstruct residual changes; promote only an exact match. Subsequent stages read the authoritative result. Genesis plus 1199 transitions; 1200 records of 576 bytes.

## Wire format
This version is deliberately distinct from Python JXONOUTER01/JXONINNER01 and legacy JXSTATE0001; no wire compatibility is claimed. The new outer ID is JXONNAT0001; inner ID is JXINNAT0001. Both use fixed black 1x1 GIF previews with 20 ms delays. Profile bytes JXN1 + BE32(1200) + random 32-byte salt form the manifest. Outer frame payload: LE64 frame, LE64 attempt sequence, AES-256-GCM ciphertext and 16-byte tag. HKDF-SHA256 with domain string JXONNAT0001 AES-256-GCM derives a 32-byte container key from the external master and fresh salt. Nonce is BE96(attempt sequence); AAD binds manifest, previous ciphertext-record SHA-256 (zero initially), and the two LE64 fields. Failed injected attempts consume distinct nonces. Inner payload: LE64 frame, 576 raw record bytes, SHA256 of those preceding bytes. Both decoders require the fixed profile, exact count, valid trailer and bounded payloads. Replay performs semantic verification, not merely authentication.

## Evidence
The locally compiled C++17/OpenSSL executable reproduced the original online emulator's two golden digests, with 613888 transitions, 153265 neighbour-influenced decisions and 230811 toggles. Local self-test completed (3.45 s), including wrong key, tampering, truncation, trailing bytes, and online ciphertext/semantic/frame-index rejection with unchanged authoritative state. Native emit plus full verification took 1.774 s; separate replay took 0.872 s. Standard GIF parser reported 1200 frames. Actual wall times are specific to the test host, not sustained 120 Hz rendering. Both source blob hashes matched the locally compiled sources.
Raw records SHA-256: 65edefd3f66322630d5cef1b8e7cf379ff0c1703bdd8f5b4695db5b1c11c178b
Final swarm SHA-256: 89000b71492522666f9b49654ed358b03bd2009757ccf3c026eb8ae5ce682463

## Boundaries
Standalone native executable, not a shared VM ABI or automatic replacement for all other runtime targets. The archive is buffered in memory and emitted only after full replay succeeds, but file output is not crash-atomic and may overwrite an existing path. No protection against replay of a complete valid archive, independent security audit, hardware-backed key management, or production deployment. The original animated visual trace remains a separate artifact; the native format uses black previews. The current reference executes a fixed deterministic binary threshold swarm rather than a trainable ANN. Full repository CI and integration review are required before promotion to main.
