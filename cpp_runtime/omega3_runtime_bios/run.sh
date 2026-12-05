#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -O3 -std=c++17 -Dmain=ann_main -c ann_runtime.cpp -o ann.o
g++ -O3 -std=c++17 bios.cpp ann.o -lcrypto -o bios
./bios --make-rom
./bios > results.txt
g++ -O2 -std=c++17 generated.cpp -o generated
./generated > actual.txt
cmp actual.txt expected.txt
sha256sum bios_state.bin bios.rom > replay.sha256
./bios > replay.txt
cmp results.txt replay.txt
sha256sum -c replay.sha256
# Fault tests isolated from the committed output.
for mode in kernel runtime rom; do
  d=$(mktemp -d)
  cp bios bios.rom "$d/"
  if [ "$mode" = rom ]; then
    printf '\377' | dd of="$d/bios.rom" bs=1 seek=1000 conv=notrunc status=none
    arg=; expected=1
  elif [ "$mode" = kernel ]; then arg=--fault-kernel; expected=2
  else arg=--fault-runtime; expected=3; fi
  status=0
  (cd "$d"; ./bios $arg) > "fault_${mode}.txt" 2>&1 || status=$?
  test "$status" = "$expected"
  test ! -e "$d/bios_state.bin"
  rm -rf "$d"
  echo "$mode rejection: pass (exit $status)"
done
python3 - <<'PY'
from pathlib import Path
r=dict(l.split('=',1) for l in Path('results.txt').read_text().splitlines() if '=' in l)
assert r['runtime_receipt_root']==r['root']
assert r['boot_state_root']=='baadf29f2c3390dabc0ece0a3c7a1a1d946771b1bde6615fab1568238323c194'
assert r['active_tiles']=='128'
assert len(Path('bios_state.bin').read_bytes())==128*520
assert len(Path('bios.rom').read_bytes())==1024
print('Independent boot root, runtime receipt root, snapshot length and ROM length: pass')
PY
echo 'Generated native C++: 58 functions x 256 inputs verified against expected output'
