"""Regenerate the original seed-41 cross-language regression fixture."""
import numpy as np
from pathlib import Path
Q = [977146, 452367, 218881, 93683, -35867, -198472, -354959, 629965, 10296, 16939, 83419, 24002, 9895, -83419, -57141, 0, 0, 823729, 711319, 619506, 526367, 434169, 330922, 160393, -20846, 4171, -2987, -21901, 15321, 9904, 4064, 0, 0, 365063, 258327, 124914, 32541, -86118, -180657, 167233, 3154, 20767, -666, 6971, -10910, 1867, -9302, 0, 0, 341279, 224222, 142942, 57843, -42642, -120876, 126964, -1355, -7794, -7131, 4291, -11687, 576, -15013, 0, 0, 302005, 207520, 129759, 957, -78662, -150330, 132040, 6334, 3843, 19060, 4577, 5923, -442, 5518, 0, 0]
S=8; N=S**3
r=np.random.default_rng(41)
touch=np.column_stack((r.integers(0,1290,N),r.integers(0,2796,N)))
y,x=np.indices((96,128),dtype=np.int32)
bayer=((x*11+y*7+(x*y)%53)%256).astype(np.uint8)
hist=np.bincount(bayer.ravel(),minlength=256).reshape(8,32).sum(axis=1)
sensor=np.array([np.roll(hist,int(s)) for s in r.integers(0,8,N)])
cpu=(touch[:,0,None]+touch[:,1,None]*np.arange(1,7))%65521
weights=((np.arange(1,17)[:,None]*np.arange(3,11)[None,:])%11)-5
neural=np.maximum(0,sensor@weights.T)
base=np.column_stack((cpu*1024//65521,np.minimum(neural[:,:10],65521)*1024//65521))
def neighbors(a):
    cube=a.reshape(S,S,S,-1)
    return sum(np.roll(cube,d,axis=ax) for ax in range(3) for d in (1,-1)).reshape(N,-1)
seq=[base]
for _ in range(4):
    h=seq[-1]
    seq.append(np.maximum(0,(2*h+neighbors(h)+2*base)//10))
pred=(np.column_stack((np.full(N,1024),*seq))@np.array(Q)+2**19)//2**20
target=1000+2*base[:,0]+3*(neighbors(base[:,1:2])[:,0]//6)+base[:,6]
rows=np.column_stack((touch,sensor,cpu,neural,seq[-1],pred,target))
with Path("fixture.txt").open("w") as f:
    f.write(" ".join(map(str,Q))+"\n")
    for row in rows: f.write(" ".join(map(str,row))+"\n")
