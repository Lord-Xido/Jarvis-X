"""Bounded DM-ERGU v1 numerical reference; standard library only."""
import hashlib
import json
import random

N, L, S = 10**9, 10**7, 8
K = S**3
POLICIES = (1, 2, 4)


def split(x):
    if len(x) != 3 or any(type(v) is not int or not 0 <= v < N for v in x):
        raise ValueError("global coordinate")
    q, r = zip(*(divmod(v, L) for v in x))
    return q[0]+100*q[1]+10000*q[2], r


def join(u, r):
    if type(u) is not int or not 0 <= u < 10**6 or len(r) != 3 or any(type(v) is not int or not 0 <= v < L for v in r):
        raise ValueError("local coordinate")
    return tuple(L*a+b for a,b in zip((u%100,u//100%100,u//10000),r))


def morton(x,y,z):
    return sum(((v>>i)&1)<<(3*i+j) for i in range(3) for j,v in enumerate((x,y,z)))


def codec(data, inverse=False):
    if len(data) != K:
        raise ValueError("tile length")
    b = bytearray(data)
    for s in ((64,8,1) if inverse else (1,8,64)):
        for base in range(0,K,8*s):
            for k in range(1,8):
                b[base+k*s] ^= b[base]
    return bytes(b)


COORDS = [(x,y,z) for z in range(S) for y in range(S) for x in range(S)]
NB = [None]*K
for x,y,z in COORDS:
    NB[morton(x,y,z)] = tuple(morton((x+dx)%S,(y+dy)%S,(z+dz)%S) for dx,dy,dz in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)))


def step(b,u,a):
    d = 6*(2+a)
    return bytes((6*v+sum(b[j] for j in NB[i])+6*a*u[i]+d//2)//d for i,v in enumerate(b))


def reference(b,u,a):
    out = bytearray(K)
    d = 6*(2+a)
    for x,y,z in COORDS:
        i = morton(x,y,z)
        total = 6*b[i]+6*a*u[i]
        for axis in range(3):
            for sign in (-1,1):
                p = [x,y,z]
                p[axis] = (p[axis]+sign)%S
                total += b[morton(*p)]
        out[i] = (total+d//2)//d
    return bytes(out)


def loss(b,u):
    return sum((v-w)**2 for v,w in zip(b,u))


def run(iterations=1000, fault=17):
    if type(iterations) is not int or not 1 <= iterations <= 1000:
        raise ValueError("iteration budget")
    rng = random.Random(20261202)
    state = bytes(rng.randrange(256) for _ in range(K))
    target = bytes(80+(i*17)%16 for i in range(K))
    initial = loss(state,target)
    root = bytes(32)
    accepted = rejected = changed = 0
    for t in range(iterations):
        before = state
        original = codec(codec(before),True)
        a, proposed = min(((a,step(original,target,a)) for a in POLICIES),key=lambda p:(loss(p[1],target),p[0]))
        encoded = bytearray(codec(proposed))
        if t == fault:
            encoded[0] ^= 1
        candidate = codec(encoded,True)
        valid = original == before and candidate == reference(before,target,a) and loss(candidate,target) <= loss(before,target)
        if valid:
            state = candidate
            accepted += 1
            changed += state != before
        else:
            rejected += 1
        root = hashlib.sha256(root+t.to_bytes(4,'big')+bytes((a,int(valid)))+hashlib.sha256(before).digest()+hashlib.sha256(candidate).digest()+hashlib.sha256(state).digest()).digest()
    return dict(nodes=K,iterations=iterations,accepted=accepted,rejected=rejected,changed=changed,initial_sse=initial,final_sse=loss(state,target),audit_root=root.hex())


def selftest():
    rng = random.Random(42)
    for _ in range(1000):
        x = tuple(rng.randrange(N) for _ in range(3))
        assert join(*split(x)) == x
        b = bytes(rng.randrange(256) for _ in range(K))
        assert codec(codec(b),True) == b
    for x in ((0,0,0),(N-1,N-1,N-1),(L,L-1,0)):
        assert join(*split(x)) == x
    assert len(set(map(lambda p:morton(*p),COORDS))) == K
    a = run()
    assert a == run()
    assert a['accepted'] == 999 and a['rejected'] == 1
    assert a['final_sse'] <= a['initial_sse']
    print(json.dumps(a,sort_keys=True))


if __name__ == '__main__':
    selftest()
