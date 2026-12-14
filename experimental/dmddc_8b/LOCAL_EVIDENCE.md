# Local reproduction — 2026-12-14

Original release manifest: 9/9 verified. Recompiled original engine with GCC C++17 -O3 -Wall -Wextra -pedantic. Fresh results:

```
PASS address_roundtrips=10001 random_tile_tests=256 frames=60 iterations=236 voxel_updates=7733248 snapshot_voxel_roundtrips=1966080 fault_rejections=6 seconds=0.188038
PASS independent_numpy_frames=60 components=1966080 max_abs_error=3.4694469519536142e-18 max_mass_error=4.4408920985006262e-16
```

Fresh states.raw, encoded_final.bin and trace.csv matched the original files byte for byte. The original GIF metadata was rechecked: 1100x680, 60 frames, 7200 ms. Timing is machine-dependent; no GPU benchmark.

Local reference SHA-256 (not mandatory cross-platform floating-point hashes):

- states.raw: 257c0de0d90b328b81a297aa9a5553ea1aa2940792481f4c81fd2e740082c668
- encoded_final.bin: 4c03efd0e332e7b1eab5faac9f4e6bf61a9ca0fae7597dbd91668148759a5d95
- trace.csv: bec5ba9bb16929abc4946ac5951a28ba328b0bb0ae8629ab9d47c73798cc324d
- original GIF: cd46be9734da4a3d512ce74a3c54000bb16fdccbb1124d4ff01967a34000b208

This isolated experiment represents a periodic field only; its comparison checks are not cryptographic authentication or production transactions. Generated binaries and images are not committed; regenerate locally or via CI.
