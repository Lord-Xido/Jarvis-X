import ctypes, hashlib, json, time, subprocess, tempfile
from pathlib import Path
import numpy as np
from engine import lib, transform, power_transform
T=10**18

def ref(b,s,inv=False):
 a=np.frombuffer(b,np.uint8).reshape(s[::-1]).copy()
 for ax in ([0,1,2] if inv else [2,1,0]):
  a=np.moveaxis(a,ax,0)
  if inv: np.bitwise_xor.accumulate(a,axis=0,out=a)
  else: a[1:] = a[1:] ^ a[:-1]
  a=np.moveaxis(a,0,ax)
 return a.tobytes()

def main():
 rng=np.random.default_rng(20261205); cases=[]; comparisons=0; begin=time.perf_counter()
 for s in [(2,2,2),(3,5,7),(32,32,32),(4,1024,1024),(4,128,968),(1,1,1)]:
  raw=rng.integers(0,256,np.prod(s),dtype=np.uint8).tobytes()
  assert transform(raw,s)==ref(raw,s); assert transform(ref(raw,s),s,True)==raw; comparisons+=2
  for t in [0,1,2,3,17,63,999999,10**6,T-1,T]:
   a,f=power_transform(raw,s,t); back,r=power_transform(a,s,t,True); assert back==raw; comparisons+=1
   if t<=17:
    expected=raw
    for _ in range(t): expected=ref(expected,s)
    assert a==expected; comparisons+=1
   if t==T: assert a==raw
   if t in (T-1,T): cases.append(dict(shape=s,steps=t,changed=a!=raw,forward=f,reverse=r,sha256=hashlib.sha256(a).hexdigest()))
  a,_=power_transform(raw,s,123456789); a,_=power_transform(a,s,987654321); b,_=power_transform(raw,s,1111111110); assert a==b; comparisons+=1
 # actual one million complete forward/inverse cycles on an eight-byte cube
 lib.jx_cycles.argtypes=[ctypes.c_void_p,*([ctypes.c_size_t]*4),ctypes.c_uint64,ctypes.POINTER(ctypes.c_uint64)]; lib.jx_cycles.restype=ctypes.c_int
 a=bytearray(range(8)); buf=(ctypes.c_uint8*8).from_buffer(a); stats=(ctypes.c_uint64*4)(); t=time.perf_counter(); assert lib.jx_cycles(buf,8,2,2,2,10**6,stats)==0 and a==bytearray(range(8)); elapsed=time.perf_counter()-t
 # Rejection must leave destination unmodified.
 assert lib.jx_transform(buf,8,3,2,2,0)!=0 and a==bytearray(range(8))
 assert lib.jx_transform(buf,8,2,2,2,2)!=0 and a==bytearray(range(8))
 try: power_transform(bytes(a),(2,2,2),T+1); raise AssertionError('accepted invalid iteration count')
 except ValueError: pass
 result=dict(all_pass=True,iteration_grid=[10**6]*3,logical_iterations=T,independent_comparisons=comparisons,shape_count=6,accelerated_cases=cases,actual_cycles=dict(cycles=stats[3],dispatched_instructions=stats[0],axis_shift_passes=stats[1],verified_commits=stats[2],seconds=elapsed,cube_bytes=8),invalid_geometry_rejected=True,invalid_direction_rejected=True,invalid_steps_rejected=True,elapsed_seconds=time.perf_counter()-begin)
 Path('vm_verification.json').write_text(json.dumps(result,indent=2)); print(json.dumps({k:v for k,v in result.items() if k!='accelerated_cases'},indent=2))
if __name__=='__main__': main()
