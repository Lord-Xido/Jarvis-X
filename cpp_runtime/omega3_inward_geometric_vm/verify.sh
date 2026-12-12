#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"
cp "$here/verify.py" .
"${CXX:-g++}" -std=c++20 -O3 -Wall -Wextra "$here/jx_inward.cpp" -lcrypto -o jx_inward
./jx_inward million 1000000
python3 verify.py
./jx_inward replay 1000000 million.bin
cmp million.state replay.state
cmp million.bin replay.bin
printf '%s\n' '490120a55b45db6e0f1099fd6e4739d0532d8009da76663e4bc646380726ad0e  million.bin' '51857c1fb4b193ccde2cd86710440e713a81233b1e5abc5233d06be09f84ed3d  million.state' | sha256sum -c -
"${CXX:-g++}" -std=c++20 -O1 -g -fsanitize=undefined -fno-sanitize-recover=all "$here/jx_inward.cpp" -lcrypto -o jx_ubsan
./jx_ubsan sanitizer 10000
