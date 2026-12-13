#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
sha256sum -c <(grep '  omega3.cpp$' SHA256SUMS.txt)
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror omega3.cpp -o "$tmp/omega3"
"$tmp/omega3" --self-test | tee "$tmp/self-test.txt"
grep -Fx 'PASS 16188 checks' "$tmp/self-test.txt"
grep -Fx 'Executed epochs: 2' "$tmp/self-test.txt"
grep -Fx 'Exactly skipped fixed-point epochs: 999999998' "$tmp/self-test.txt"
grep -Fx 'Non-fixed-point epochs executed: 1000' "$tmp/self-test.txt"
grep -Fx 'Rollback: PASS' "$tmp/self-test.txt"
"$tmp/omega3" --emit-demo "$tmp/demo.om3"
(cd "$tmp" && sha256sum -c <(printf '%s\n' '4ad0d0ad9cae7e8fab17e218392a7e95bd9cc72f6498a590b1c5eb1b4d04fa34  demo.om3'))
"$tmp/omega3" --run "$tmp/demo.om3" 1000000000 | tee "$tmp/run.txt"
grep -Fx 'Committed executed=2 fixed-point-skipped=999999998 nonzero-voxels=2 reference-ops=26 optimized-ops=22' "$tmp/run.txt"
grep -Fx 'r5=4' "$tmp/run.txt"
