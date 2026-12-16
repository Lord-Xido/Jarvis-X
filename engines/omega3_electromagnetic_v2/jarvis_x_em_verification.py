import numpy as np
rng=np.random.default_rng(20261216)
S=10**24
# K = 10^(24*S^(S+1)), and K mod 3n = n for n=10^d, d small

def P(p,n):
 x,y,z=p;return (y,z,(x+1)%n)
def jump(p,r,n):
 q,s=divmod(r,3); x,y,z=p
 a=[(x,y,z),(y,z,x+1),(z,x+1,y+1)][s]
 return tuple((v+q)%n for v in a)
checks=0
for n in (10,100,1000):
 for _ in range(20):
  p=tuple(map(int,rng.integers(0,n,3)));v=p
  for i in range(n):v=P(v,n)
  assert v==jump(p,n,n);assert jump(v,2*n,n)==p;checks+=1
n=10**9;p=(123,456,789);v=jump(p,n,n)
print('permutation checks',checks,'example',p,v,'inverse',jump(v,2*n,n))
N=8; dt=.3; T=12
# field arrays (batch, component, x,y,z)
def curl(a,forward):
 def d(v,axis):return np.roll(v,-1,axis=axis)-v if forward else v-np.roll(v,1,axis=axis)
 x,y,z=a[:,0],a[:,1],a[:,2]
 return np.stack((d(z,2)-d(y,3),d(x,3)-d(z,1),d(y,1)-d(x,2)),axis=1)
def div(a,forward):
 def d(v,axis):return np.roll(v,-1,axis=axis)-v if forward else v-np.roll(v,1,axis=axis)
 return sum(d(a[:,i],i+1) for i in range(3))
D0=curl(rng.normal(size=(4,3,N,N,N)),False)
D0/=np.sqrt(np.sum(D0**2,axis=(1,2,3,4),keepdims=True))
Pmat=rng.normal(size=(5,3,N,N,N));Pmat/=np.sqrt(np.sum(Pmat**2,axis=(1,2,3,4),keepdims=True))
x,y,z=np.indices((N,N,N));reg=(x>=N//2).astype(int)+2*(y>=N//2).astype(int)
def run(theta,d0=D0,check=False):
 eps=np.asarray(theta)[reg][None,None];E=d0/eps;H=np.zeros_like(E)
 def energy(e,h):return .5*np.sum(eps*e*e+h*(h-dt*curl(e,True)),axis=(1,2,3,4))
 e0=energy(E,H)
 for i in range(T):
  H=H-dt*curl(E,True);E=E+dt*curl(H,False)/eps
 out=np.einsum('bcxyz,pcxyz->pb',E,Pmat)
 if check:return out, float(np.max(np.abs(div(eps*E,False)))),float(np.max(np.abs(div(H,True)))),float(np.max(np.abs(energy(E,H)-e0)/e0))
 return out
ref=run([1.3,2.2,1.7,2.7]); norm=np.sum(ref**2)
def loss(t):return np.sum((run(t)-ref)**2)/norm
th=np.array([2.,2.,2.,2.]);initial=loss(th);accepted=0
for _ in range(50):
 h=1e-4;g=np.array([(loss(th+h*e)-loss(th-h*e))/(2*h) for e in np.eye(4)])
 old=loss(th);step=1.
 for j in range(20):
  t=np.clip(th-step*g,1,3)
  if loss(t)<old:th=t;accepted+=1;break
  step*=.5
W,de,dh,er=run(th,check=True)
a=rng.normal(size=(20,4));d=np.einsum('bi,icxyz->bcxyz',a,D0);direct=run(th,d);pred=W@a.T
print('initial loss',initial,'final loss',loss(th),'accepted',accepted,'theta',th)
print('holdout superposition max abs',np.max(np.abs(direct-pred)),'relative target error',np.linalg.norm(direct-ref@a.T)/np.linalg.norm(ref@a.T))
print('div D',de,'div H',dh,'relative discrete energy drift',er)
# Exhaustive ideal 4-bit words, decoded from direct simulated electromagnetic outputs.
words=np.array([[(-1.)**((i>>j)&1) for j in range(4)] for i in range(16)])
field_words=run(th,np.einsum('bi,icxyz->bcxyz',words,D0))
recovered=np.linalg.pinv(W)@field_words
bits=(recovered<0).T
decoded=bits@np.array([1,2,4,8]);assert np.array_equal(decoded,np.arange(16))
print('decoded words',len(decoded),'rank',np.linalg.matrix_rank(W),'condition',np.linalg.cond(W),'min decision margin',np.min(np.abs(recovered)))
# Check round trip of sparse logical mode addresses.
addresses=[(i,2*i,3*i) for i in range(4)]
for i in range(16):
 original={addresses[j]: (i>>j)&1 for j in range(4)}
 enc={jump(p,n,n):b for p,b in original.items()}
 dec={jump(p,2*n,n):b for p,b in enc.items()}
 assert dec==original
