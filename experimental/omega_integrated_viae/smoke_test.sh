#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
"${CXX:-g++}" -O3 -std=c++17 jarvis_omega_integrated.cpp -lz -lcrypto -o "$tmp/omega"
python3 - "$tmp" <<'PY'
import pathlib, random, sys
p = pathlib.Path(sys.argv[1])
p.joinpath("structured.bin").write_bytes(bytes((i // 16 + i // 256) % 256 for i in range(32781)))
r = random.Random(42)
p.joinpath("noise.bin").write_bytes(bytes(r.randrange(256) for _ in range(32768)))
PY
"$tmp/omega" run "$tmp/out" "$tmp/structured.bin" "$tmp/noise.bin" | tee "$tmp/receipt.txt"
grep -q 'Morton round trips=1000000 PASS; causal traversal=3 PASS' "$tmp/receipt.txt"
grep -q 'candidate_roundtrips=1000 fault_rejections=150' "$tmp/receipt.txt"
test "$(wc -l < "$tmp/out/trace.csv")" -eq 1001
for name in 0_structured.bin 1_noise.bin; do
    "$tmp/omega" decode "$tmp/out/$name.jxo" "$tmp/$name.recovered"
    cmp "$tmp/${name#*_}" "$tmp/$name.recovered"
done
python3 - "$tmp/out/0_structured.bin.jxo" "$tmp/corrupt.jxo" <<'PY'
import pathlib, sys
b = bytearray(pathlib.Path(sys.argv[1]).read_bytes())
b[-1] ^= 1
pathlib.Path(sys.argv[2]).write_bytes(b)
PY
if "$tmp/omega" decode "$tmp/corrupt.jxo" "$tmp/bad.out"; then
    echo "FAIL: corrupted archive accepted" >&2
    exit 1
fi
echo "PASS: CLI round trips and corruption rejection"
