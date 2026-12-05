"""Authorized offline multimedia inspection; no input code execution or DRM bypass."""
import argparse, hashlib, io, json, math, os, struct, subprocess, tempfile, warnings, zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
import fitz
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes
from engine import transform, power_transform, morton
LIMIT=32*1024*1024; TILE=32768; PIXELS=20_000_000
Image.MAX_IMAGE_PIXELS=PIXELS

def sha(b): return hashlib.sha256(b).hexdigest()
def canonical(x): return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def entropy(b):
    return -sum((v/len(b))*math.log2(v/len(b)) for v in Counter(b).values()) if b else 0.0

def read_input(p):
    with Path(p).open('rb') as f: b=f.read(LIMIT+1)
    if not b or len(b)>LIMIT: raise ValueError('source must be 1 byte to 32 MiB')
    return b

def identify(b):
    if b.startswith(b'%PDF-'): return 'pdf'
    if b[:4]==b'RIFF' and b[8:12]==b'WEBP': return 'image'
    if b[:4]==b'RIFF' and b[8:12]==b'WAVE': return 'audio'
    if b.startswith((b'\x89PNG\r\n\x1a\n',b'\xff\xd8\xff',b'GIF87a',b'GIF89a')): return 'image'
    if len(b)>=12 and b[4:8]==b'ftyp': return 'video_or_audio'
    if b.startswith((b'ID3',b'fLaC',b'OggS')): return 'video_or_audio'
    try:
        s=b.decode('utf-8'); return 'text' if '\x00' not in s and sum(c.isprintable() or c in '\r\n\t' for c in s)>=.95*len(s) else 'binary'
    except UnicodeDecodeError: return 'binary'

def structure(b,kind):
    out={'kind':kind,'signature_hex':b[:16].hex(),'source_bytes':len(b)}
    if b[:4]==b'RIFF' and len(b)>=12:
        declared=struct.unpack_from('<I',b,4)[0]+8; end=min(len(b),declared); p=12; chunks=[]
        while p+8<=end and len(chunks)<4096:
            tag=b[p:p+4].decode('ascii','replace'); n=struct.unpack_from('<I',b,p+4)[0]; q=p+8+n
            if q+(n&1)>end: raise ValueError('truncated RIFF chunk')
            chunks.append({'tag':tag,'offset':p,'payload_offset':p+8,'bytes':n,'sha256':sha(b[p+8:q])}); p=q+(n&1)
        out.update(riff_type=b[8:12].decode('ascii','replace'),declared_file_bytes=declared,chunks=chunks,complete=(p==end and declared==len(b)))
    elif len(b)>=12 and b[4:8]==b'ftyp':
        p=0; boxes=[]
        while p+8<=len(b) and len(boxes)<4096:
            n=struct.unpack_from('>I',b,p)[0]; tag=b[p+4:p+8].decode('ascii','replace'); head=8
            if n==1:
                if p+16>len(b): raise ValueError('truncated extended box')
                n=struct.unpack_from('>Q',b,p+8)[0]; head=16
            elif n==0: n=len(b)-p
            if n<head or p+n>len(b): raise ValueError('invalid box length')
            boxes.append({'tag':tag,'offset':p,'bytes':n});p+=n
        out.update(boxes=boxes,complete=p==len(b))
    return out

def binary(b):
    return {'sha256':sha(b),'entropy_bits_per_byte':entropy(b),'byte_histogram':[int(v) for v in np.bincount(np.frombuffer(b,np.uint8),minlength=256)],'blocks':[{'offset':i,'bytes':len(b[i:i+TILE]),'sha256':sha(b[i:i+TILE])} for i in range(0,len(b),TILE)]}

def visual(b,kind):
    if kind!='image': return {'status':'not_applicable'}
    with warnings.catch_warnings():
        warnings.simplefilter('error',Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(b)) as im:
            w,h=im.size
            if w*h>PIXELS: raise ValueError('pixel budget')
            meta={'format':im.format,'original_mode':im.mode,'width':w,'height':h,'frames':getattr(im,'n_frames',1),'metadata_keys':sorted(im.info.keys())}
            raw=im.convert('RGBA').tobytes()
    a=np.frombuffer(raw,np.uint8).reshape(h,w,4); rows=[]; stages=0
    for y in range(0,h,512):
        for x in range(0,w,512):
            tile=a[y:y+512,x:x+512].copy(); th,tw=tile.shape[:2]; r=tile.tobytes(); s=(4,tw,th)
            # Nontrivial predecessor of the 10^18 identity endpoint.
            enc,f=power_transform(r,s,10**18-1); back,g=power_transform(enc,s,10**18-1,True)
            if back!=r: raise RuntimeError('pixel CTR mismatch')
            stages+=f['axis_shift_passes']+g['axis_shift_passes']; rows.append({'coordinate':[x,y,0],'shape':[4,tw,th],'morton':str(morton(x,y,0)),'sha256':sha(r),'encoded_sha256':sha(enc),'exact':True})
    lum=(77*a[:,:,0].astype(np.int32)+150*a[:,:,1].astype(np.int32)+29*a[:,:,2].astype(np.int32)+128)//256
    meta.update(pixel_sha256=sha(raw),pixels=w*h,rgba_bytes=len(raw),mean_rgba=a.mean(axis=(0,1)).tolist(),mean_luma=float(lum.mean()),mean_gradient_x=float(np.abs(np.diff(lum,axis=1)).mean()) if w>1 else 0.,mean_gradient_y=float(np.abs(np.diff(lum,axis=0)).mean()) if h>1 else 0.,tiles=rows,all_exact=True,logical_steps_per_transform=str(10**18-1),axis_shift_passes=stages,frame_scope='first decoded frame only')
    return meta

def pdf(b,kind):
    if kind!='pdf': return {'status':'not_applicable'}
    with fitz.open(stream=b,filetype='pdf') as d:
        if d.needs_pass: return {'status':'locked; no password bypass'}
        rows=[]
        for i in range(min(len(d),32)):
            p=d[i]; streams=p.get_contents(); rows.append({'page':i,'width_pt':p.rect.width,'height_pt':p.rect.height,'text_characters':len(p.get_text()[:1_000_000]),'image_references':len(p.get_images()),'content_xrefs':streams[:4096]})
        return {'pages':len(d),'xref_count':d.xref_length(),'pages_inspected':rows,'scope':'first 32 pages; text count capped; no active PDF content executed'}

def media(b,kind):
    if kind not in ('audio','video_or_audio'): return {'status':'not_applicable'}
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'input';p.write_bytes(b)
        # Restrict protocols to local file/pipe; do not follow network resources.
        cmd=['ffprobe','-v','error','-protocol_whitelist','file,pipe','-format_whitelist','wav,mov,mp3,flac,ogg','-show_entries','format=format_name,duration,size,bit_rate:stream=index,codec_name,codec_type,width,height,sample_rate,channels,r_frame_rate','-of','json',str(p)]
        q=subprocess.run(cmd,capture_output=True,timeout=15,check=True)
        result=json.loads(q.stdout)
        base=['ffmpeg','-v','error','-nostdin','-protocol_whitelist','file,pipe','-format_whitelist','wav,mov,mp3,flac,ogg','-threads','1','-i',str(p)]
        if any(v.get('codec_type')=='audio' for v in result.get('streams',[])):
            q=subprocess.run(base+['-map','0:a:0','-t','2','-ac','1','-ar','8000','-f','s16le','pipe:1'],capture_output=True,timeout=15,check=True)
            a=np.frombuffer(q.stdout,dtype='<i2').astype(np.float64)/32768
            if len(a):
                spec=np.abs(np.fft.rfft(a*np.hanning(len(a)))); spec[0]=0
                result['audio_sample']={'samples':len(a),'rate_hz':8000,'rms':float(np.sqrt(np.mean(a*a))),'peak':float(np.max(np.abs(a))),'dominant_hz':float(np.argmax(spec)*8000/len(a)),'pcm_sha256':sha(q.stdout)}
        if any(v.get('codec_type')=='video' for v in result.get('streams',[])):
            # First decoded frame scaled to a bounded 320x180 raster, not native-resolution recovery.
            q=subprocess.run(base+['-map','0:v:0','-frames:v','1','-vf','scale=320:180','-pix_fmt','rgba','-f','rawvideo','pipe:1'],capture_output=True,timeout=15,check=True)
            r=q.stdout
            if len(r)!=320*180*4:raise ValueError('unexpected video frame size')
            s=(4,320,180);e=transform(r,s);back=transform(e,s,True)
            if back!=r:raise RuntimeError('video frame CTR mismatch')
            result['video_sample']={'width':320,'height':180,'pixels':57600,'rgba_sha256':sha(r),'encoded_sha256':sha(e),'exact':True}
        result['scope']='stream metadata, first two seconds of audio and first scaled video frame where applicable; source bytes archived separately'
        return result

def text_probe(b,kind):
    if kind!='text':return {'status':'not_applicable'}
    s=b.decode('utf-8');return {'characters':len(s),'lines':len(s.splitlines()),'words':len(s.split()),'encoding':'UTF-8','code_execution':False}

def pack_block(raw):
    padded=raw.ljust(TILE,b'\0'); shape=(32,32,32)
    a=np.frombuffer(padded,np.uint8); pred=np.zeros_like(a); pred[1:]=a[:-1]
    residual=(a^pred).tobytes()
    options=[padded,zlib.compress(padded,3),zlib.compress(transform(padded,shape),3),zlib.compress(transform(residual,shape),3)]
    mode=min(range(len(options)),key=lambda m:len(options[m]));return mode,options[mode],len(raw)

def unpack_block(mode,blob,n):
    if mode not in range(4) or not 1<=n<=TILE:raise ValueError('invalid mode or length')
    if mode:
        d=zlib.decompressobj(); r=d.decompress(blob,TILE+1)
        if not d.eof or d.unused_data or d.unconsumed_tail:raise ValueError('invalid compressed block')
    else:r=blob
    if len(r)!=TILE:raise ValueError('invalid block size')
    if mode in (2,3):r=transform(r,(32,32,32),True)
    if mode==3:r=np.bitwise_xor.accumulate(np.frombuffer(r,np.uint8)).tobytes()
    if any(r[n:]):raise ValueError('nonzero padding')
    return r[:n]

def derive(key,salt):return HKDF(algorithm=hashes.SHA256(),length=32,salt=salt,info=b'jx-media-swarm-v1').derive(key)
def getkey():
    k=bytes.fromhex(os.environ['JX_SWARM_KEY']);
    if len(k)!=32:raise ValueError('JX_SWARM_KEY must be 32 bytes in hex')
    return k

def archive(b,out,key,workers):
    salt=os.urandom(32); aes=AESGCM(derive(key,salt)); out.mkdir(mode=0o700)
    with ThreadPoolExecutor(max_workers=workers) as ex: blocks=list(ex.map(pack_block,[b[i:i+TILE] for i in range(0,len(b),TILE)]))
    rows=[]
    for i,(mode,payload,n) in enumerate(blocks):
        original=b[i*TILE:i*TILE+n]; meta={'index':i,'mode':mode,'used':n,'sha256':sha(original),'coordinate':[i,0,0],'morton':str(morton(i,0,0))}
        nonce=i.to_bytes(12,'big'); c=aes.encrypt(nonce,payload,canonical(meta))
        if unpack_block(mode,aes.decrypt(nonce,c,canonical(meta)),n)!=original:raise RuntimeError('block CTR mismatch')
        (out/f'{i:06d}.bin').write_bytes(c); rows.append(meta)
    manifest={'version':1,'source_bytes':len(b),'source_sha256':sha(b),'blocks':rows}
    (out/'manifest.bin').write_bytes(salt+aes.encrypt(b'\xff'*12,canonical(manifest),b'JXSW1'))
    if restore(out,key)!=b:raise RuntimeError('file CTR mismatch')
    return {'all_exact':True,'source_sha256':sha(b),'blocks':len(rows),'mode_counts':dict(Counter(str(r['mode']) for r in rows)),'archive_bytes':sum(p.stat().st_size for p in out.iterdir())}

def restore(out,key):
    m=(out/'manifest.bin').read_bytes(); aes=AESGCM(derive(key,m[:32])); doc=json.loads(aes.decrypt(b'\xff'*12,m[32:],b'JXSW1'))
    if doc['version']!=1 or not 0<doc['source_bytes']<=LIMIT or len(doc['blocks'])!=(doc['source_bytes']+TILE-1)//TILE:raise ValueError('manifest bounds')
    result=bytearray()
    for i,r in enumerate(doc['blocks']):
        if r['index']!=i:raise ValueError('manifest order')
        c=(out/f'{i:06d}.bin').read_bytes(); p=unpack_block(r['mode'],aes.decrypt(i.to_bytes(12,'big'),c,canonical(r)),r['used'])
        if sha(p)!=r['sha256']:raise ValueError('block hash')
        result.extend(p)
    if len(result)!=doc['source_bytes'] or sha(result)!=doc['source_sha256']:raise ValueError('source hash')
    return bytes(result)

def inspect(path,out,key,workers=4):
    b=read_input(path);kind=identify(b);out=Path(out);out.mkdir(mode=0o700,parents=True,exist_ok=False)
    tasks={'container':lambda:structure(b,kind),'binary':lambda:binary(b),'vision':lambda:visual(b,kind),'document':lambda:pdf(b,kind),'media':lambda:media(b,kind),'text':lambda:text_probe(b,kind)}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        jobs={name:ex.submit(fn) for name,fn in tasks.items()}; results={}
        for name,f in jobs.items():
            try:results[name]={'status':'ok','result':f.result()}
            except Exception as e:results[name]={'status':'error','error':type(e).__name__+': '+str(e)[:300]}
    receipt=archive(b,out/'archive',key,workers)
    report={'kind':kind,'source_sha256':sha(b),'source_bytes':len(b),'workers':workers,'agents':results,'reconstruction':receipt,'inspection_complete':all(v['status']=='ok' for v in results.values())}
    (out/'report.json').write_text(json.dumps(report,indent=2));return report

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('inspect');a.add_argument('file');a.add_argument('output');a.add_argument('--workers',type=int,choices=range(1,9),default=4)
    a=sub.add_parser('restore');a.add_argument('archive');a.add_argument('output');args=p.parse_args();key=getkey()
    if args.cmd=='inspect':
        r=inspect(args.file,args.output,key,args.workers);print(json.dumps({k:v for k,v in r.items() if k!='agents'},indent=2))
    else:
        data=restore(Path(args.archive),key)
        with Path(args.output).open('xb') as f:f.write(data)
        print(sha(data))
if __name__=='__main__':main()
