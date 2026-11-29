#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
cxx="${CXX:-g++}"
"$cxx" -O3 -std=c++17 omega_vm.cpp -o "$tmp/omega_vm"
"$tmp/omega_vm" assemble 1000000000 999 999999999 3 all "$tmp/final.jxb"
cmp final.jxb "$tmp/final.jxb"
"$tmp/omega_vm" run final.jxb "$tmp/frame.ppm" "$tmp/trace.csv"
printf '%s  %s\n' a935e3faf5409d922765816599dbee2ac19bfc9f6f065d80e6e12f16625f38d2 "$tmp/frame.ppm" | sha256sum -c -
mkdir "$tmp/results"
"$tmp/omega_vm" test "$tmp/results" | tee "$tmp/results/receipt.txt"
grep -Fq 'iterations=1000 tune=800 holdout=200 vm_runs=5000 comparisons=4000 address_roundtrips=2000000 fault_rejections=2000 tuning_instructions=115000 PASS' "$tmp/results/receipt.txt"
test "$(wc -l < "$tmp/results/vm_tuning.csv")" -eq 1001
grep -Fxq PASS "$tmp/results/receipt.txt"
echo 'PASS: fixed program replay and full optimisation regression'
