import numpy as np
from pathlib import Path
import csv
s=np.fromfile('states.raw',dtype='<f8').reshape(60,32,32,32)
a=np.zeros((32,32,32));a[16,16,8]=1;a[16,16,23]=.8;a[23,8,16]=.6;a[8,23,16]=.4
err=0
for i in range(60):
 if i:
  for _ in range(4):
   a=.5*a+sum(np.roll(a,k,axis) for axis in (2,1,0) for k in (1,-1))/12
 err=max(err,float(np.max(np.abs(a-s[i]))))
 assert np.allclose(a,s[i],atol=1e-14,rtol=0)
 assert np.isfinite(s[i]).all() and (s[i]>=0).all()
mass=float(np.max(np.abs(s.sum(axis=(1,2,3))-2.8)))
assert mass<1e-11
print(f'PASS independent_numpy_frames=60 components={s.size} max_abs_error={err:.17g} max_mass_error={mass:.17g}')
