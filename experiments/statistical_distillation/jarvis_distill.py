import numpy as np,zlib,bz2,lzma,struct,hashlib,json,sys,sysconfig,pathlib,time
from sklearn.datasets import load_sample_image,load_digits,load_diabetes
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
import warnings
warnings.filterwarnings('ignore',category=ConvergenceWarning)
# Generic causal context: previous byte at lag L, and byte position modulo P.
def ctx(x,l,p):
 a=np.zeros(len(x),np.uint8);a[l:]=x[:-l];return a.astype(int)+256*(np.arange(len(x))%p)
def fit(x,l,p,ann=False):
 a=ctx(x,l,p);ct=np.bincount(a*256+x,minlength=p*65536).reshape(p*256,256);n=ct.sum(1)
 if not ann:return ct.argmax(1).astype(np.uint8)
 ids=np.arange(p*256);v=ids%256;features=np.column_stack([v/255,*[((v>>k)&1) for k in range(8)],np.eye(p)[ids//256]])
 rng=np.random.default_rng(2026);i=rng.choice(len(x),min(8192,len(x)),replace=False)
 net=MLPRegressor(hidden_layer_sizes=(24,16),max_iter=35,random_state=2026,batch_size=256,learning_rate_init=.005)
 net.fit(features[a[i]],x[i]/255);return np.clip(np.rint(net.predict(features)*255),0,255).astype(np.uint8)
def pack(x,l,p,table):
 r=x-table[ctx(x,l,p)];t=zlib.compress(table.tobytes(),9);return struct.pack('<BIHI',4,l,p,len(t))+t+zlib.compress(r.tobytes(),9)
def unpack(b):
 if b[0]==0:return b[1:]
 if b[0] in (1,2,3):return (zlib.decompress,bz2.decompress,lzma.decompress)[b[0]-1](b[1:])
 _,l,p,s=struct.unpack('<BIHI',b[:11]);t=zlib.decompress(b[11:11+s]);r=zlib.decompress(b[11+s:]);x=bytearray(len(r))
 for i,v in enumerate(r):x[i]=(v+t[(i%p)*256+(x[i-l] if i>=l else 0)])&255
 return bytes(x)
def base(x):
 b=x.tobytes();return {'raw':b'\0'+b,'deflate':b'\1'+zlib.compress(b,9),'bzip2':b'\2'+bz2.compress(b,9),'xz':b'\3'+lzma.compress(b,preset=6)}
def run(name,x):
 x=np.ascontiguousarray(x,dtype=np.uint8).ravel();n=len(x)//5;tr=x[:n];va=x[n:2*n];te=x[2*n:];scores=[]
 for l in list(range(1,65))+[96,128,192,256,384,512,640,1024,1280,1920,2048,4096]:
  if l>=n//4:continue
  a=tr[:-l]//16;b=tr[l:]//16;c=np.bincount(a.astype(int)*16+b,minlength=256).reshape(16,16);q=c/c.sum();m=q.sum(0)[None,:]*q.sum(1)[:,None];ok=q>0;scores.append((-float(np.sum(q[ok]*np.log2(q[ok]/m[ok]))),l))
 lags=[v for _,v in sorted(scores)[:3]];models=[]
 for l in lags:
  for p in (1,2,3,4,8):
   t=fit(tr,l,p);models.append((len(pack(va,l,p,t)),l,p,t))
 models.sort(key=lambda a:a[:3]);_,sl,sp,st=models[0];neural=[]
 for _,l,p,_ in models[:3]:
  t=fit(tr,l,p,True);neural.append((len(pack(va,l,p,t)),l,p,t))
 neural.sort(key=lambda a:a[:3]);_,nl,np_,nt=neural[0];vb=base(va);vb['statistical']=pack(va,sl,sp,st);vb['ann']=pack(va,nl,np_,nt);choice=min(vb,key=lambda k:len(vb[k]));tb=base(te);tb['statistical']=pack(te,sl,sp,st);tb['ann']=pack(te,nl,np_,nt)
 for k,b in tb.items():assert unpack(b)==te.tobytes(),(name,k)
 safe=min(['raw',choice],key=lambda k:len(tb[k]));o={'name':name,'total_bytes':len(x),'test_bytes':len(te),'lag_candidates':len(scores),'stat_candidates':len(models),'ann_candidates':len(neural),'lags':lags,'stat_context':[sl,sp],'ann_context':[nl,np_],'validation_sizes':{k:len(b) for k,b in vb.items()},'test_sizes':{k:len(b) for k,b in tb.items()},'validation_winner':choice,'ctr_winner':safe,'verified':len(tb),'sha256':hashlib.sha256(te.tobytes()).hexdigest()};print(json.dumps(o),flush=True);return o
def main():
 rng=np.random.default_rng(20261202);ds={}
 for name in ('china.jpg','flower.jpg'):
  pix=load_sample_image(name).reshape(-1,3);ds[name+' pixel-permuted']=pix[rng.permutation(len(pix))].ravel()
 ds['handwritten digits']=load_digits().images.astype(np.uint8).ravel();ds['clinical tabular floats']=np.frombuffer(load_diabetes().data.astype('<f8').tobytes(),np.uint8)
 paths=sorted(pathlib.Path(sysconfig.get_path('stdlib')).glob('*.py'))[:12];ds['Python source']=np.frombuffer(b'\n'.join(p.read_bytes() for p in paths),np.uint8)
 ds['global shuffle']=rng.permutation(ds['flower.jpg pixel-permuted']);ds['already compressed']=np.frombuffer(zlib.compress(ds['china.jpg pixel-permuted'].tobytes(),9),np.uint8);ds['uniform pseudorandom']=rng.integers(0,256,200000,dtype=np.uint8)
 t=time.time();results=[run(k,v) for k,v in ds.items()];pathlib.Path(__file__).with_name('jarvis_distill_results.json').write_text(json.dumps({'protocol':'20/20/60 split. Validation chooses model and codec, test raw fallback. Compiled prediction LUT serialized, residual DEFLATE; shared decoder not counted.','source_files':[p.name for p in paths],'runtime_seconds':time.time()-t,'results':results},indent=2))
if __name__=='__main__':main()
