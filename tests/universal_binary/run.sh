#!/usr/bin/env bash
set -euo pipefail
mkdir -p build/universal
python3 - <<'PY'
from pathlib import Path
p=Path('build/universal')
fixtures={
 'single.bin':bytes([0]),
 'text.txt':b'JARVIS-X universal binary object\\n',
 'pdf-signature.bin':b'%PDF-1.7\\n'+bytes(range(256)),
 'png-signature.bin':bytes.fromhex('89504e470d0a1a0a')+bytes(range(256)),
 'mp4-signature.bin':bytes.fromhex('000000186674797069736f6d')+bytes(range(256)),
 'zip-signature.bin':b'PK\\x03\\x04'+bytes(range(256)),
 'elf-signature.bin':b'\\x7fELF'+bytes(range(256)),
 'uniform.bin':b'Q'*1048576,
 'boundary.bin':bytes((i*17+31)%256 for i in range(1048576+17)),
 'random.bin':__import__('random').Random(20261229).randbytes(2*1048576+9),
}
for name,data in fixtures.items(): (p/name).write_bytes(data)
# Generate structurally valid WAV and BMP fixtures using Python's standard library.
import io, wave, struct
wav=io.BytesIO()
with wave.open(wav,'wb') as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000)
    w.writeframes(b''.join(struct.pack('<h',((i*97)%65536)-32768) for i in range(8000)))
(p/'valid-audio.wav').write_bytes(wav.getvalue())
width,height=16,16
row_stride=((width*3+3)//4)*4
pixels=b''.join(bytes([(x*13)%256,(y*17)%256,((x+y)*11)%256]) for y in range(height) for x in range(width))
bmp=bytearray(b'BM'+struct.pack('<IHHI',54+len(pixels),0,0,54))
bmp+=struct.pack('<IiiHHIIiiII',40,width,height,1,24,0,len(pixels),2835,2835,0,0)
bmp+=pixels
(p/'valid-image.bmp').write_bytes(bmp)
print('fixtures',len(fixtures)+2)
PY
for f in build/universal/*.bin build/universal/*.txt; do
  [ -f "$f" ] || continue
  name=$(basename "$f")
  build/jx3d_media encode "$f" "build/universal/${name}.jxtb"
  build/jx3d_media verify "build/universal/${name}.jxtb" "$f"
  build/jx3d_media decode "build/universal/${name}.jxtb" "build/universal/${name}.restored"
  cmp "$f" "build/universal/${name}.restored"
  sha256sum "$f" "build/universal/${name}.restored"
done
# Self-application to the actual repository adapter source.
build/jx3d_media encode cloud_runtime/tib/jx3d_media_stream.cpp build/universal/self.jxtb
build/jx3d_media verify build/universal/self.jxtb cloud_runtime/tib/jx3d_media_stream.cpp
build/jx3d_media decode build/universal/self.jxtb build/universal/self.cpp
cmp cloud_runtime/tib/jx3d_media_stream.cpp build/universal/self.cpp
# Reject damaged encoded streams.
cp build/universal/self.jxtb build/universal/corrupt.jxtb
python3 - <<'PY'
from pathlib import Path
p=Path('build/universal/corrupt.jxtb')
b=bytearray(p.read_bytes());assert len(b)>32
b[-1]^=1
p.write_bytes(b)
PY
if build/jx3d_media verify build/universal/corrupt.jxtb; then
  echo 'ERROR: corrupt stream accepted' >&2; exit 1
fi
# Reject truncated stream.
head -c 20 build/universal/self.jxtb > build/universal/truncated.jxtb
if build/jx3d_media verify build/universal/truncated.jxtb; then
  echo 'ERROR: truncated stream accepted' >&2; exit 1
fi
echo 'PASS: exact repository adapter roundtrip, self-encoding, corruption and truncation gates'
