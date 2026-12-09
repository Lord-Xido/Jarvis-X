#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
python3 make_fixture.py "$tmp/source.png"
"${CXX:-g++}" -O3 -std=c++17 optimized.cpp -o "$tmp/optimized" -lpng -lcrypto
"$tmp/optimized" "$tmp/source.png" test
horizon="$(python3 -c 'print(10**54)')"
"$tmp/optimized" "$tmp/source.png" run 40 "$horizon" 1000 "$tmp/horizon.bin" "$tmp/projection.png"
"$tmp/optimized" "$tmp/source.png" verify "$tmp/horizon.bin"
"$tmp/optimized" "$tmp/source.png" query "$tmp/horizon.bin" 40000 40000 40000
