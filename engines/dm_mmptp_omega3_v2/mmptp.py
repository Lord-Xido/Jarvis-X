"""DM-MMPTP v2 bounded research prototype. Trusted local PDFs only."""
import base64, hashlib, io, itertools, json, math, random, time, wave, zlib, csv, threading
from functools import lru_cache
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.request import Request, urlopen
import numpy as np
from PIL import Image, ImageDraw
from reportlab.pdfgen import canvas
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, NameObject
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

LIMIT=1<<20
PDF_LIMIT=4<<20
HERE=Path(__file__).resolve().parent

def sha(b): return hashlib.sha256(b).hexdigest()
def canonical(d): return json.dumps(d,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode('ascii')
def require(ok,msg):
    if not ok: raise ValueError(msg)

def sample():
    pic=Image.new('RGB',(64,64)); d=ImageDraw.Draw(pic)
    for y in range(64): d.line((0,y,63,y),fill=(y*4,100,255-y*4))
    d.rectangle((12,12,51,51),outline='white',width=2)
    b=io.BytesIO(); pic.save(b,format='PNG')
    frames=[]
    for x in range(0,48,8):
        f=Image.new('RGB',(64,32),'navy'); ImageDraw.Draw(f).ellipse((x,8,x+15,23),fill='cyan'); frames.append(f)
    g=io.BytesIO(); frames[0].save(g,format='GIF',save_all=True,append_images=frames[1:],duration=80,loop=0)
    a=io.BytesIO()
    with wave.open(a,'wb') as w:
        w.setparams((1,2,8000,0,'NONE','not compressed'))
        w.writeframes((np.sin(np.arange(4000)*2*np.pi*440/8000)*12000).astype('<i2').tobytes())
    return [('message.txt','text/plain',b'VIP360: verify, reconstruct, commit.\n'*64),('image.png','image/png',b.getvalue()),('audio.wav','audio/wav',a.getvalue()),('motion.gif','image/gif',g.getvalue()),('mesh.obj','text/plain',b'v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n'),('program.bin','application/octet-stream',bytes([0x0c])+bytes(11)),('intent.json','application/json',canonical({'operation':'verify-only','grid':[16,16,16]}))]

@lru_cache(None)
def morton_idx(side):
    m=np.arange(side**3,dtype=np.int64); xyz=[]
    for axis in range(3):
        q=np.zeros_like(m)
        for bit in range(side.bit_length()-1): q|=((m>>(3*bit+axis))&1)<<bit
        xyz.append(q)
    return np.ravel_multi_index(tuple(xyz),(side,)*3)

def encode(raw,c):
    side,perm,pred,level=c; n=side**3; rows=(len(raw)+n-1)//n
    p=np.zeros(rows*n,dtype=np.uint8); p[:len(raw)]=np.frombuffer(raw,np.uint8)
    a=np.empty((rows,n),np.uint8); a[:,morton_idx(side)]=p.reshape(rows,n)
    a=a.reshape((rows,side,side,side)).transpose((0,)+tuple(i+1 for i in perm)).copy()
    if pred:
        axis=pred; hi=[slice(None)]*4; lo=hi.copy(); hi[axis]=slice(1,None); lo[axis]=slice(None,-1)
        a[tuple(hi)]=a[tuple(hi)]^a[tuple(lo)]
    return zlib.compress(a.tobytes(),level)

def decode(blob,c,length):
    side,perm,pred,level=c
    require(side in (2,4,8,16,32) and sorted(perm)==[0,1,2] and pred in range(4) and level in range(10),'config')
    require(0<length<=LIMIT,'length'); n=side**3; rows=(length+n-1)//n; expected=rows*n
    d=zlib.decompressobj(); data=d.decompress(blob,expected+1)
    require(len(data)==expected and d.eof and not d.unused_data and not d.unconsumed_tail,'bounded decompression')
    a=np.frombuffer(data,np.uint8).reshape((rows,side,side,side))
    if pred: a=np.bitwise_xor.accumulate(a,axis=pred)
    a=a.transpose((0,)+tuple(1+perm.index(i) for i in range(3))).reshape(rows,n)
    raw=a[:,morton_idx(side)].tobytes(); require(not any(raw[length:]),'padding')
    return raw[:length]

def cover():
    b=io.BytesIO(); c=canvas.Canvas(b,pagesize=(612,792),invariant=1)
    c.setFillColorRGB(.05,.12,.21); c.rect(0,580,612,212,fill=1,stroke=0)
    c.setFillColorRGB(1,1,1); c.setFont('Helvetica-Bold',27); c.drawString(48,716,'DM-MMPTP / 2.0')
    c.setFont('Helvetica',13); c.drawString(48,684,'Multimodal multimedia transfer | Research prototype')
    c.setFillColorRGB(.08,.15,.22); c.setFont('Helvetica-Bold',17); c.drawString(48,535,'Verified computational message')
    c.setFont('Helvetica',12)
    lines=['This document carries a signed manifest and a losslessly encoded','three-dimensional payload volume. Use the companion decoder to','authenticate the manifest and reconstruct all original files.','','Included modalities: text, PNG, WAV, GIF, OBJ, inert bytecode and JSON.','','Operation: verify-only. No attached code is executed.','Transport demonstration: local HTTP; production requires HTTPS.','','Trust the public key through an independent channel.','The visible page is informational, not covered by the manifest signature.']
    for i,l in enumerate(lines): c.drawString(48,503-i*20,l)
    c.setFont('Helvetica',10); c.drawString(48,52,'DM-MMPTP | Bounded prototype | No production security or PDF conformance claim')
    c.save(); return b.getvalue()
COVER=cover()

def pdf_pack(parts):
    w=PdfWriter(clone_from=PdfReader(io.BytesIO(COVER))); w.pdf_header='%PDF-2.0'; af=ArrayObject()
    for name,blob,mime in sorted(parts):
        a=w.add_attachment(name,blob); a.associated_file_relationship=NameObject('/Data'); a.subtype=NameObject('/'+mime)
        ref=w._add_object(a.pdf_object); af.append(ref); w.root_object["/Names"]["/EmbeddedFiles"]["/Names"][-1]=ref
    w.root_object[NameObject('/AF')]=af
    b=io.BytesIO(); w.write(b); return b.getvalue()

def pack(raw,entries,c,key,kind='request',mid='demo-001'):
    blob=encode(raw,c)
    m={'protocol':'DM-MMPTP/2.0','kind':kind,'message_id':mid,'operation':'verify-only','config':c,'length':len(raw),'raw_sha256':sha(raw),'encoded_sha256':sha(blob),'files':entries}
    mb=canonical(m); sig=key.sign(mb)
    return pdf_pack([('manifest.json',mb,'application/json'),('volume.bin',blob,'application/octet-stream'),('manifest.sig',sig,'application/octet-stream')]),len(blob)

def extract_parts(pdf):
    require(len(pdf)<=PDF_LIMIT,'PDF size'); r=PdfReader(io.BytesIO(pdf),strict=True)
    items=list(r.attachment_list); require(len(items)==3 and {x.name for x in items}=={'manifest.json','volume.bin','manifest.sig'},'attachment names')
    return {a.name:a.content for a in items}

def unpack(pdf,pub,kind='request',mid='demo-001'):
    p=extract_parts(pdf); mb=p['manifest.json']; require(len(mb)<=65536,'manifest size'); pub.verify(p['manifest.sig'],mb)
    m=json.loads(mb); require(canonical(m)==mb,'manifest serialization'); require(m['protocol']=='DM-MMPTP/2.0' and m['operation']=='verify-only' and m['kind']==kind and m['message_id']==mid,'policy')
    require(sha(p['volume.bin'])==m['encoded_sha256'],'encoded hash'); raw=decode(p['volume.bin'],m['config'],m['length']); require(sha(raw)==m['raw_sha256'],'raw hash')
    out={}; offset=0
    for f in m['files']:
        n=f['length']; require(type(n)==int and n>=0 and offset+n<=len(raw) and f['name'] not in out,'file range')
        b=raw[offset:offset+n]; require(sha(b)==f['sha256'],'file hash'); out[f['name']]=b; offset+=n
    require(offset==len(raw),'manifest coverage'); return out,m,raw

def digest(b): return 'sha-256=:'+base64.b64encode(hashlib.sha256(b).digest()).decode()+':'

def main():
    files=sample(); raw=b''.join(x[2] for x in files); expected={x[0]:x[2] for x in files}; entries=[{'name':n,'mime':m,'length':len(b),'sha256':sha(b)} for n,m,b in files]
    key=Ed25519PrivateKey.generate(); pub=key.public_key(); (HERE/'demo_public_key.hex').write_text(pub.public_bytes(Encoding.Raw,PublicFormat.Raw).hex()+'\n')
    baseline=(4,(0,1,2),0,0); pool=list(itertools.product((2,4,8,16,32),itertools.permutations(range(3)),range(4),range(10))); pool.remove(baseline); random.Random(360).shuffle(pool); configs=[baseline]+pool[:999]
    best=None; rows=[]; start=time.perf_counter()
    for i,c in enumerate(configs,1):
        pdf,n=pack(raw,entries,c,key); decoded,_,r=unpack(pdf,pub); require(decoded==expected and r==raw,'byte mismatch')
        if best is None or len(pdf)<best[0]: best=(len(pdf),c,pdf,n,i)
        rows.append([i,*[str(x) for x in c],n,len(pdf),best[0]])
    elapsed=time.perf_counter()-start; size,c,pdf,n,idx=best; (HERE/'request.pdf').write_bytes(pdf)
    with (HERE/'iterations.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['iteration','side','permutation','predictor','zlib_level','encoded_bytes','pdf_bytes','best_pdf_bytes']); w.writerows(rows)
    # Independently tamper each authenticated attachment, and test wrong key/role.
    parts=extract_parts(pdf); fails=0
    for target in parts:
        bad=dict(parts); b=bytearray(bad[target]); b[len(b)//2]^=1; bad[target]=bytes(b)
        p=pdf_pack([(k,v,'application/octet-stream') for k,v in bad.items()])
        try: unpack(p,pub)
        except Exception: fails+=1
        else: raise RuntimeError('tamper accepted')
    for pk,kind,mid in [(Ed25519PrivateKey.generate().public_key(),'request','demo-001'),(pub,'response','demo-001'),(pub,'request','wrong')]:
        try: unpack(pdf,pk,kind,mid)
        except Exception: fails+=1
        else: raise RuntimeError('policy failure accepted')
    response,_=pack(raw,entries,c,key,'response'); (HERE/'response.pdf').write_bytes(response)
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                n=int(self.headers['Content-Length']); require(self.path=='/verify' and 0<n<=PDF_LIMIT and self.headers['Content-Type']=='application/pdf','HTTP policy')
                incoming=self.rfile.read(n); require(self.headers['Content-Digest']==digest(incoming),'HTTP digest'); _,manifest,recovered=unpack(incoming,pub)
                reply,_=pack(recovered,manifest['files'],c,key,'response',manifest['message_id'])
                self.send_response(200); self.send_header('Content-Type','application/pdf'); self.send_header('Content-Length',str(len(reply))); self.send_header('Content-Digest',digest(reply)); self.end_headers(); self.wfile.write(reply)
            except Exception: self.send_error(400)
        def log_message(self,*args): pass
    with HTTPServer(('127.0.0.1',0),Handler) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
        try:
            req=Request(f'http://127.0.0.1:{server.server_port}/verify',pdf,{'Content-Type':'application/pdf','Content-Digest':digest(pdf)},method='POST')
            with urlopen(req,timeout=5) as res:
                b=res.read(); require(res.status==200 and res.headers['Content-Digest']==digest(b),'HTTP response'); require(unpack(b,pub,'response')[0]==expected,'HTTP roundtrip')
        finally: server.shutdown(); thread.join()
    result={'iterations':len(rows),'byte_exact':len(rows),'modalities':len(files),'raw_bytes':len(raw),'best_linear_zlib_bytes':min(len(zlib.compress(raw,l)) for l in range(10)),'baseline_pdf_bytes':rows[0][-2],'baseline_encoded_bytes':rows[0][-3],'best_pdf_bytes':size,'best_encoded_bytes':n,'best_config':c,'best_iteration':idx,'elapsed_seconds':round(elapsed,3),'negative_tests_rejected':fails,'http_loopback':'200 OK; digest, signature and exact bytes verified','raw_sha256':sha(raw)}
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__':
    import argparse
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    ap=argparse.ArgumentParser(); ap.add_argument('--verify',type=Path); ap.add_argument('--key',type=Path); ap.add_argument('--kind',choices=['request','response'],default='request'); ap.add_argument('--extract',type=Path)
    args=ap.parse_args()
    if args.verify:
        if not args.key: ap.error('--key is required with --verify')
        pk=Ed25519PublicKey.from_public_bytes(bytes.fromhex(args.key.read_text().strip()))
        files,m,_=unpack(args.verify.read_bytes(),pk,args.kind)
        if args.extract:
            args.extract.mkdir(parents=True,exist_ok=True)
            for name,data in files.items():
                require(Path(name).name==name and name not in ('.','..') and '/' not in name and chr(92) not in name,'unsafe filename')
                with (args.extract/name).open('xb') as f: f.write(data)
        print(json.dumps(m,indent=2))
    else: main()
