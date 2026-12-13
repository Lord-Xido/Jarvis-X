#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
(cd "$here" && sha256sum -c SHA256SUMS)
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"
"${CXX:-g++}" -std=c++17 -O3 -Wall -Wextra "$here/neural_operator.cpp" -lzstd -lcrypto -o neural_operator
./neural_operator selftest
./neural_operator train fresh_model.txt | tee train.log
./neural_operator evaluate "$here/model.txt" | tee default.log
./neural_operator evaluate "$here/adapted_model.txt" | tee adapted.log
python3 - <<'PY'
import re
from pathlib import Path
s = Path("train.log").read_text()
def mse(tag):
    return float(re.search(r"^"+tag+r" .*?mse=([\d.eE+-]+)", s, re.M)[1])
assert mse("after_holdout") < mse("before_holdout"), "training regression"
assert "sgd_steps=96000 checkpoint_replay=PASS" in s
Path("volume.raw").write_bytes(bytes((x*x+3*y+5*z+x*y*z)%256 for y in range(64) for x in range(128) for z in range(12)))
PY
./neural_operator adapt "$here/model.txt" volume.raw test.bin 128 64 12 candidate.txt
./neural_operator decode test.bin test.raw
cmp volume.raw test.raw
./neural_operator evaluate candidate.txt
./neural_operator encode "$here/model.txt" volume.raw replay1.bin 128 64 12
./neural_operator encode "$here/model.txt" volume.raw replay2.bin 128 64 12
cmp replay1.bin replay2.bin
python3 - <<'PY'
from pathlib import Path
b = bytearray(Path("test.bin").read_bytes())
b[-1] ^= 1
Path("corrupt.bin").write_bytes(b)
Path("bad_model.txt").write_text(Path("candidate.txt").read_text()+"\ntrailing\n")
PY
if ./neural_operator decode corrupt.bin bad.raw; then echo "corrupt ROM accepted"; exit 1; fi
test ! -e bad.raw
if ./neural_operator evaluate bad_model.txt; then echo "malformed checkpoint accepted"; exit 1; fi
(cd "$here" && sha256sum -c SHA256SUMS)
echo "Neural operator v5 verification PASS"
