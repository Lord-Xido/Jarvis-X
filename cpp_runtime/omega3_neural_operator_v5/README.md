# JARVIS-X Omega^3 — Neural Geometric Operator Intelligence v5
C++17 reference implementation derived from v4. Two decimal 10^6 cubed domains: data byte addresses (packed XYZ) and operator ranks (base 10^6). Logical pairings 10^36; two 60-bit fields stored in two uint64_t words (128 physical bits). No dense allocation of either domain. V4 reversible polynomial encoder and JXOS0001 ROM format retained. operator_space.cpp has its entry point renamed v4_main to allow reuse.

## Build and reproduce
Requires C++17 compiler, OpenSSL libcrypto and Zstandard development libraries.
```
g++ -std=c++17 -O3 -Wall -Wextra neural_operator.cpp -lzstd -lcrypto -o neural_operator
./neural_operator selftest
./neural_operator train fresh_model.txt
./neural_operator evaluate fresh_model.txt
./neural_operator encode fresh_model.txt volume.raw test.bin 128 64 12
./neural_operator decode test.bin test.raw
cmp volume.raw test.raw
# optional online feedback to a separate model checkpoint
./neural_operator adapt fresh_model.txt volume.raw adapt.bin 128 64 12 next_model.txt
./neural_operator evaluate next_model.txt
```
Full 8K experiment uses the original raw 7680x4320 RGB8 file (99,532,800 bytes), not a PNG container. It is not bundled. Convert the original 8K PNG with Pillow Image.open(...).convert('RGB').tobytes(). Expected raw SHA-256 is recorded in hashes.txt.
```
./neural_operator adapt model.txt image.rgb run.bin 7680 4320 3 candidate_model.txt
./neural_operator decode run.bin run.rgb
cmp image.rgb run.rgb
```
Output paths must be new. `resume MODEL` runs the synthetic training procedure again, starting from the existing checkpoint and replacing it. `adapt` keeps the starting checkpoint unchanged and saves a separate candidate model only after staged ROM readback. This is not an atomic multi-file transaction, authentication, or crash durability. No automatic promotion of candidate weights. Use validation and independent task evaluation before promotion.

## Model and training
19 features: entropy, zero fraction, dimensions, first/second modular differences along X/Y/Z (mean circular magnitude and zero fraction), mixed XY difference magnitude and zero fraction. 32 tanh hidden units and 23 linear cost outputs. 1,399 parameters (640 + 759). Full supervised SGD on true verified codec-cost labels, 160 synthetic training fields, 64 separate-seed same-generator held-out fields. 600 epochs, 96,000 SGD steps. Target cost = bytes/raw + (4*nonzero_coefficients + level)/512. Raw cost/level are proxies; not measured energy. During online adaptation, observed catalogue costs only contribute to masked MSE; unobserved outputs contribute zero direct loss. No learned prediction is ever used as an integrity proof. Evaluation reports mean normalized cost regret, mean per-field cost ratio and exact minimum hit counts; the held-out shortlist metric includes top 3 plus raw and Zstd fallback, not XY/mutation. This is distinct from deployed shortlist.

## Runtime
For each tile, infer 23 scores, propose top 3, add raw, Zstd6, XY delta6 and one coordinate mutation of the best ANN proposal (deduplicated, max 7 candidates). A generated mutation can address beyond the catalogue but is evaluated directly, not predicted by ANN. Encode and decode every candidate before ranking by true score; stage winner and verify full frame SHA-256 using v4 decoder. Commit the ROM by hard-link creation after successful readback. All data bytes are reconstructed exactly; ROM headers do not contain ANN weights. Decoder works independently of ANN. Data depth limited to 16 and tile bands to 64 MiB in inherited implementation. Local single-user files only.

## Results and limitations
See train.log, adapted.log, image.log, volume.log, selftest.log, hashes.txt and fault.log. 510 online SGD steps on 8K image. Full frame identical to v4 ROM, no storage improvement. Measured adapt run slower than previously measured v4; not a matched speed benchmark. Heldout MSE rose after adaptation; shortlist hit rate improved slightly, other metrics mixed. Keep model.txt as default; adapted_model.txt is experimental. On existing structured volume v5 produced 1741 B vs v4 744 B, showing search quality tradeoff. V4 remains useful for wider exploration. ANN ranks 23 policies, not all 10^18 operators; bounded search is not global optimization. Training on synthetic fields does not establish broad real-world generalisation. No language understanding or image synthesis. No general-purpose bytecode VM added. Numerical replay tested locally, not cross-platform bitwise reproducibility. Timing excludes training for the image test and includes staged readback; no energy or GPU measurements.

## Repository verification
Run `bash verify.sh` from this module. CI generates its own small 128x64x12 fixture; the historic full 8K experiment is documented but not re-run in CI. SHA256SUMS checks the imported sources and model checkpoints. Training checks use a relative holdout improvement rather than demanding cross-platform floating point bit identity. The baseline codec is included as a source dependency. `model.txt` is the default reference; `adapted_model.txt` is experimental. No generated executables or large binary ROMs are committed.
