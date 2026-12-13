import numpy as np,zlib,struct,json,pathlib,sysconfig,time,torch,hashlib
from numba import njit
from sklearn.datasets import load_sample_image,load_digits,load_diabetes
import jarvis_distill as prior
R=1<<23; T=4096
@njit
def en(x,l,p,f,c):
 s=np.int64(R);o=np.empty(len(x)*2+16,np.uint8);k=0
 for i in range(len(x)-1,-1,-1):
  a=(i%p)*16+(int(x[i-l])//16 if i>=l else 0);b=int(x[i]);v=np.int64(f[a,b]);lim=np.int64((R>>12)<<8)*v
  while s>=lim:o[k]=s&255;k+=1;s>>=8
  s=((s//v)<<12)+(s%v)+np.int64(c[a,b])
 return s,o[:k][::-1].copy()
@njit
def de(n,l,p,f,c,lookup,s,stream):
 x=np.empty(n,np.uint8);k=0
 for i in range(n):
  a=(i%p)*16+(int(x[i-l])//16 if i>=l else 0);u=s&4095;b=lookup[a,u];x[i]=b;s=np.int64(f[a,b])*(s>>12)+u-np.int64(c[a,b])
  while s<R:s=(s<<8)|np.int64(stream[k]);k+=1
 return x,k,s
def ctx(x,l,p):
 a=np.zeros(len(x),np.int32);a[l:]=x[:-l]//16;return a+16*(np.arange(len(x))%p)
def counts(x,l,p):return np.bincount(ctx(x,l,p)*256+x,minlength=p*4096).reshape(p*16,256)
def quant(probs):
 q=probs*(T-256);f=np.floor(q).astype(int)+1
 for i in range(len(f)):
  k=T-f[i].sum();f[i,np.argsort(-(q[i]-np.floor(q[i])))[:k]]+=1
 assert np.all(f.sum(1)==T);return f.astype(np.uint16)
def neural(ct,p):
 torch.manual_seed(2026);ids=np.arange(len(ct));v=ids%16
 features=np.column_stack([v/15,*[((v>>k)&1) for k in range(4)],np.eye(p)[ids//16]]).astype('float32');x=torch.from_numpy(features);y=torch.from_numpy(ct.astype('float32'));y=y/y.sum();net=torch.nn.Sequential(torch.nn.Linear(x.shape[1],48),torch.nn.Tanh(),torch.nn.Linear(48,256));opt=torch.optim.Adam(net.parameters(),lr=.035)
 for _ in range(160):
  opt.zero_grad();loss=-(y*torch.log_softmax(net(x),1)).sum();loss.backward();opt.step()
 with torch.no_grad():return torch.softmax(net(x),1).numpy().astype('float64')
def cdf(f):return (np.cumsum(f,axis=1,dtype=np.int64)-f).astype(np.uint16)
def pack(x,l,p,f):
 tab=zlib.compress(f.astype('<u2').tobytes(),9);s,stream=en(x,l,p,f,cdf(f));return struct.pack('<IIHII',len(x),l,p,len(tab),s)+tab+stream.tobytes()
def unpack(b):
 n,l,p,sz,s=struct.unpack('<IIHII',b[:18]);f=np.frombuffer(zlib.decompress(b[18:18+sz]),dtype='<u2').reshape(p*16,256).copy();lookup=np.array([np.repeat(np.arange(256,dtype=np.uint8),row) for row in f]);x,k,state=de(n,l,p,f,cdf(f),lookup,s,np.frombuffer(b[18+sz:],np.uint8));assert k==len(b)-18-sz and state==R;return x.tobytes()
def run(x,rec):
 n=len(x)//5;tr=x[:n];va=x[n:2*n];te=x[2*n:];assert hashlib.sha256(te.tobytes()).hexdigest()==rec['sha256'];cand=[]
 for l in rec['lags']:
  for p in (1,2,3,4,8):
   ct=counts(tr,l,p);f=quant((ct+.5)/(ct.sum(1,keepdims=True)+128));cand.append((len(pack(va,l,p,f)),l,p,ct,f))
 cand.sort(key=lambda a:a[:3]);nn=[]
 for _,l,p,ct,_ in cand[:3]:
  f=quant(neural(ct,p));nn.append((len(pack(va,l,p,f)),l,p,f))
 nn.sort(key=lambda a:a[:3]);sv,sl,sp,_,sf=cand[0];nv,nl,np_,nf=nn[0];st=pack(te,sl,sp,sf);nt=pack(te,nl,np_,nf);assert unpack(st)==te.tobytes() and unpack(nt)==te.tobytes();sizes=dict(rec['test_sizes']);sizes.update({'stat_rans':len(st)+1,'ann_rans':len(nt)+1});vs=dict(rec['validation_sizes']);vs.update({'stat_rans':sv+1,'ann_rans':nv+1});winner=min(vs,key=vs.get);safe=min([winner,'raw'],key=sizes.get);r={'name':rec['name'],'test_sizes':sizes,'validation_sizes':vs,'stat_context':[sl,sp],'ann_context':[nl,np_],'validation_winner':winner,'ctr_winner':safe,'verified':2,'stat_candidates':len(cand),'ann_candidates':len(nn),'sha256':rec['sha256']};print(json.dumps(r),flush=True);return r
def main():
 torch.set_num_threads(1);rng=np.random.default_rng(20261202);ds={}
 for name in ('china.jpg','flower.jpg'):
  pix=load_sample_image(name).reshape(-1,3);ds[name+' pixel-permuted']=pix[rng.permutation(len(pix))].ravel()
 ds['handwritten digits']=load_digits().images.astype(np.uint8).ravel();ds['clinical tabular floats']=np.frombuffer(load_diabetes().data.astype('<f8').tobytes(),np.uint8);paths=sorted(pathlib.Path(sysconfig.get_path('stdlib')).glob('*.py'))[:12];ds['Python source']=np.frombuffer(b'\n'.join(p.read_bytes() for p in paths),np.uint8);ds['global shuffle']=rng.permutation(ds['flower.jpg pixel-permuted']);ds['already compressed']=np.frombuffer(zlib.compress(ds['china.jpg pixel-permuted'].tobytes(),9),np.uint8);ds['uniform pseudorandom']=rng.integers(0,256,200000,dtype=np.uint8)
 old=json.loads(pathlib.Path(__file__).with_name('jarvis_distill_results.json').read_text());t=time.time();res=[run(ds[r['name']],r) for r in old['results']];pathlib.Path(__file__).with_name('jarvis_probabilistic_results.json').write_text(json.dumps({'protocol':'Exploratory second pass after first test results observed. Same split; contexts and codecs selected on validation. rANS stores compressed integer probability table, header and one codec tag; training weights are not needed for decoder.','runtime_seconds':time.time()-t,'results':res},indent=2))
if __name__=='__main__':main()
