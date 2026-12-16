#!/bin/sh
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
"${CXX:-g++}" -std=c++17 -O3 -Wall -Wextra -Werror epg_omega3_v11.cpp -o "$tmp/epg"
"$tmp/epg" > "$tmp/out"
cat "$tmp/out"
# Compare deterministic per-epoch fields only; timings and winner may vary.
awk -F, 'NR>=2 && NR<=13 {print $1,$2,$3,$4,$5,$6}' epg_omega3_v11_results.txt > "$tmp/expected"
awk -F, 'NR>=2 && NR<=13 {print $1,$2,$3,$4,$5,$6}' "$tmp/out" > "$tmp/actual"
diff -u "$tmp/expected" "$tmp/actual"
grep -Fx 'geometry_roundtrips=8064 rule_roundtrips=4 logical_cells=1000000000 logical_updates=12000000000 representative_updates_per_strategy=96000 reference_comparisons=1536000 mode_changes=8114000000 fault_mismatches=8' "$tmp/out"
grep -E ' final_probe=15787$' "$tmp/out"
grep -Fx PASS "$tmp/out"
