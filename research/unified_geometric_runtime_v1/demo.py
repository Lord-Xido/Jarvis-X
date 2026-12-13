"""Produce standard media, decode into raw VM streams, run VM, reconstruct media."""
from pathlib import Path
import random, wave, struct, subprocess, hashlib
from PIL import Image
p=Path(__file__).resolve().parent
rng=random.Random(20261213)
# Balanced XOR dataset: independent held-out amplitudes and luminances.
frames=[]; pcm=bytearray(); text=bytearray(); labels=bytearray()
for t in range(96):
    a,b=divmod(t%4,2)
    lum=rng.randint(190,245) if a else rng.randint(10,65)
    if frames and lum==frames[-1].getpixel((0,0))[0]: lum+=1
    amp=rng.randint(23000,30000) if b else rng.randint(1000,6000)
    frames.append(Image.new('RGB',(16,16),(lum,lum,lum)))
    pcm.extend(struct.pack('<64h',*[amp*(-1 if i%2 else 1) for i in range(64)]))
    text.extend(f'{t:08d}'.encode()); labels.append(a^b)
Image.new('RGB',(16,16),(35,100,180)).save(p/'input.png')
frames[0].save(p/'input.gif',save_all=True,append_images=frames[1:],duration=100,loop=0,optimize=False)
with wave.open(str(p/'input.wav'),'wb') as w:
    w.setparams((1,2,640,0,'NONE','not compressed')); w.writeframes(pcm)
(p/'input.txt').write_bytes(text)
(p/'image.rgb').write_bytes(Image.open(p/'input.png').convert('RGB').tobytes())
with Image.open(p/'input.gif') as im:
    assert im.n_frames==96
    data=[]
    for i in range(im.n_frames):
        im.seek(i); assert im.info['duration']==100; data.append(im.convert('RGB').tobytes())
(p/'video.rgb').write_bytes(b''.join(data))
with wave.open(str(p/'input.wav'),'rb') as w:
    (p/'audio.pcm').write_bytes(w.readframes(w.getnframes()))
(p/'text.raw').write_bytes((p/'input.txt').read_bytes()); (p/'labels.raw').write_bytes(labels)
proc=subprocess.run([str(p/'jx'),str(p)],capture_output=True,text=True)
print(proc.stdout,end=''); print(proc.stderr,end=''); proc.check_returncode()
for i,name in enumerate(['image.rgb','video.rgb','audio.pcm','text.raw']):
    assert (p/name).read_bytes()==(p/f'decoded_{i}.raw').read_bytes()
Image.frombytes('RGB',(16,16),(p/'decoded_0.raw').read_bytes()).save(p/'output.png')
v=(p/'decoded_1.raw').read_bytes(); fs=[Image.frombytes('RGB',(16,16),v[i:i+768]) for i in range(0,len(v),768)]
fs[0].save(p/'output.gif',save_all=True,append_images=fs[1:],duration=100,loop=0,optimize=False)
with wave.open(str(p/'output.wav'),'wb') as w:
    w.setparams((1,2,640,0,'NONE','not compressed')); w.writeframes((p/'decoded_2.raw').read_bytes())
(p/'output.txt').write_bytes((p/'decoded_3.raw').read_bytes())
assert Image.open(p/'output.png').convert('RGB').tobytes()==(p/'image.rgb').read_bytes()
with Image.open(p/'output.gif') as im:
    assert im.n_frames==96
    decoded=[]
    for i in range(im.n_frames):
        im.seek(i); assert im.info['duration']==100; decoded.append(im.convert('RGB').tobytes())
    assert b''.join(decoded)==v
with wave.open(str(p/'output.wav'),'rb') as w:
    assert w.getframerate()==640 and w.getnchannels()==1 and w.getsampwidth()==2
    assert w.readframes(w.getnframes())==(p/'audio.pcm').read_bytes()
assert (p/'output.txt').read_bytes()==text
print('Standard media re-decoding: PNG, GIF (96 frames), WAV, TXT: 4/4 exact payloads')
