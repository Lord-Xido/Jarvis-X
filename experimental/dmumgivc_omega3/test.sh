#!/bin/sh
set -eu
cd "$(dirname "$0")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
"${CXX:-g++}" -std=c++17 -O3 src/multimodal.cpp -o "$work/multimodal"
"$work/multimodal" "$work/run" > "$work/result.log"
cat "$work/result.log"
grep -F 'frames=24 dual_steps=384' "$work/result.log"
grep -F 'faults_rejected=5' "$work/result.log"
python3 verify.py "$work/run"
