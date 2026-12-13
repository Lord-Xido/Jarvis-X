#!/usr/bin/env bash
set -euo pipefail
src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$src"
sha256sum -c SHA256SUMS
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
cp jx.cpp demo.py program.bin "$work/"
flags=(-O2 -std=c++17 -Wall -Wextra)
if [[ "${1:-}" == "--sanitize" ]]; then
  flags=(-O1 -g -std=c++17 -Wall -Wextra -fsanitize=address,undefined -fno-omit-frame-pointer)
elif [[ $# -ne 0 ]]; then
  echo "usage: bash verify.sh [--sanitize]" >&2
  exit 2
fi
"${CXX:-g++}" "${flags[@]}" "$work/jx.cpp" -lcrypto -o "$work/jx"
"${PYTHON:-python3}" "$work/demo.py" | tee "$work/replay.log"
cmp "$src/program.bin" "$work/program.bin"
grep -Fx 'semantic_fuel=624 reference_dispatch=624 optimised_dispatch=324' "$work/replay.log"
grep -Fx 'stencil_checks=12/12' "$work/replay.log"
grep -Fx 'negative_checks=13/13' "$work/replay.log"
grep -Fx 'Standard media re-decoding: PNG, GIF (96 frames), WAV, TXT: 4/4 exact payloads' "$work/replay.log"
echo 'Reproduction checks passed.'
