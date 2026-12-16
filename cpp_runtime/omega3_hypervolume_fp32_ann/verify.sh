#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
"${CXX:-g++}" -std=c++17 -O3 -fno-fast-math -ffp-contract=off "$here/jarvis_x_ann_omega3.cpp" -o "$tmp/jx_ann"
"$tmp/jx_ann" "$here/jarvis_x_ann_omega3.rom" | tee "$tmp/report"
python3 - "$here" "$tmp/report" <<'PY'
import hashlib, pathlib, sys
root, report = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
rom = (root / "jarvis_x_ann_omega3.rom").read_bytes()
assert rom == b"".join(bytes([op])+bytes(7) for op in [1,4,16,17,7,8,9,255])
assert hashlib.sha256(rom).hexdigest() == "3589f596ccbfdcd09c27b6bd22c48eb617d4d475c305e519a50bab2922ab0a63"
assert hashlib.sha256((root/"jarvis_x_ann_omega3.cpp").read_bytes()).hexdigest() == "5a93fae9faebf27146318a64ef77c09aba7eaac5f2f20d9c05e991902ff5c186"
values = dict(line.split("=",1) for line in report.read_text().splitlines() if "=" in line)
for k,v in {"AXIS_BITS":"9966","FULL_ADDRESS_ROUNDTRIPS":"128","FORWARD_ADDS":"1000000","VM_INSTRUCTIONS":"750250","VERIFIED_TRANSACTIONS":"125000","PAYLOAD_BYTES":"1282000","SELECTED_MODE":"2","CORRUPTIONS_REJECTED":"246","SEMANTICALLY_EQUIVALENT_MUTATIONS":"0","EARLY_HALT_ROM_REJECTED":"1","STATUS":"PASS"}.items():
    assert values.get(k) == v, (k,values.get(k),v)
print("ROM, source integrity and deterministic acceptance checks: PASS")
PY
