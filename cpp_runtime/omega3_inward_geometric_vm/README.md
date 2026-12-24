# JARVIS-X Omega^3 — Inward Geometric Boolean VM v1.0

A C++20 reference runtime derived from the supplied 30-bit Morton VM. Uses 90-bit Morton addresses over (Z/2^30 Z)^3, four binary planes, sparse 4x4x4 tile storage, true six-neighbour toroidal halo exchange, and objective-gated local state transitions. GNU/Clang unsigned 128-bit integer support and OpenSSL libcrypto are required.

## Reproduce
```
g++ -std=c++20 -O3 -Wall -Wextra jx_inward.cpp -lcrypto -o jx_inward
./jx_inward million 1000000
python3 verify.py
./jx_inward replay 1000000 million.bin
cmp million.state replay.state
```
To resume from a previous state with a validated program: `./jx_inward continued 1 million.bin million.state` (the iteration count in the supplied bytecode takes precedence over the CLI placeholder). The checkpoint is a deterministic serialized snapshot, not a crash-durable transaction log. Its SHA-256 digest is not authentication. Never load untrusted files into a privileged process. The reference does not provide a security sandbox or authenticated authorization.

## ISA
Little-endian header JXIN0001 followed by 11 64-bit words (8-bit opcode, 56-bit immediate). The validator admits the fixed pipeline LOOP(n), PERM, JUMP, FOLD, MAP, MAJ, TUNE, VERIFY, COMMIT, END, HALT. LOOP bounds 1..10,000,000. All other immediates zero. The engine reads external bytecode but does not support arbitrary branching or self-modifying instructions. Runtime parameter adaptation is kept separate from program integrity. In-memory commit occurs once per accepted or hold-state transition; the program ends after n transitions.

## Semantics and bounds
- Full virtual coordinate range; physically scheduled region is 4^3 tiles of 4^3 voxels each, four binary planes, 16,384 binary state positions (2,048 payload bytes, excluding map/runtime overhead). Outside sparse storage is zero. The cursor is folded and projected into this fixed active window; it does not visit all 2^90 coordinates. This is binary state memory, not a unified byte-addressable multimedia store.
- Rotation+XOR is a bijection on 90-bit Morton codes, octree jumps toggle any XYZ bit, and midpoint fold is reversible when its three parity residual bits are supplied. The actual mixed loop does not retain fold residuals and is not reversible. Isolated fold fast-forward has exact terminal states C-1 or C for C=2^29 after >=30 steps. No astronomical mixed-loop fast-forward claim.
- Majority uses bit-sliced seven-input threshold with real cross-tile faces. Candidate selection considers hold, majority, and one-bit correction toward a known deterministic synthetic target. Strict Hamming-loss reduction is enforced for changed words, while hold is permitted. This is not learned inference; target is directly available. Rotation changes according to local improvement but is not independently proven optimal. Updates are asynchronous across tiles, synchronous within each selected word.
- Verification checks candidate selection and local acceptance before commit; it is not an independent security boundary. Independent scalar comparisons cover the majority kernel and Python validates the final checkpoint against synthetic target. The million-iteration timing excludes tests, IO, and hashing. No baseline speedup claimed. No multimedia, 80K rendering, or production ANN training is performed by this standalone core.

Included: source, executable bytecode (million.bin), checkpoint (million.state), receipt, independent verification script and output, replay and UBSan receipts. No platform-native executable bundled.

## Repository integration
This standalone module is a reference experiment, not a replacement for the existing inward spatial VM. Run `bash verify.sh` in this directory to compile, reproduce the million-iteration run and compare the generated program and checkpoint against the recorded SHA-256 digests. Binary fixtures are generated on demand rather than checked into Git.
