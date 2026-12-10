"""Independent coordinate-dictionary recurrence; ordinary integer division."""
import pathlib
import subprocess
import sys
import tempfile

N = 1_000_000
OFF = ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1))
ZERO = (0,0)

def neighbors(p):
    return [tuple(a+b for a,b in zip(p,d)) for d in OFF]

def oracle():
    old = {}
    yield old, 0
    for t in range(22):
        seeds = {}
        if t < 7:
            seeds[(-1,0,0)] = 255
        if 5 <= t < 11:
            seeds[(2,3,-1)] = 220
        candidates = set(old) | set(seeds)
        for p in old:
            candidates.update(neighbors(p))
        nxt = {}
        for p in candidates:
            a,b = old.get(p,ZERO)
            near = [old.get(q,ZERO)[0] for q in neighbors(p)]
            peak,avg,u = max(near),sum(near)//6,seeds.get(p,0)
            h0 = (9*a+5*u)//10
            h1 = max(0,(5*peak+2*avg)//10-5)
            h2 = max(0,(3*u+2*a+b)//10-9)
            aa = min(255,(8*h0+9*h1+4*h2)//10)
            bb = min(255,(6*b+2*h1+h2)//10)
            if aa >= 4 or bb >= 4:
                nxt[p] = (aa,bb)
        old = nxt
        yield old,len(candidates)

def key(p):
    x,y,z = p
    return ((x % N)<<40)|(((y+500000)%N)<<20)|((z+500000)%N)

def expected_rows(grid):
    return [(x,y,z,a,b,key((x,y,z))) for (x,y,z),(a,b) in sorted(grid.items())]

def main():
    exe = str(pathlib.Path(sys.argv[1]).resolve())
    with tempfile.TemporaryDirectory() as tmp:
        prefix = str(pathlib.Path(tmp)/"tick_")
        trace = subprocess.check_output([exe,prefix],text=True).splitlines()
        pos = 0
        counts = []
        header = b"P6\n512 512\n255\n"
        for t,(grid,count) in enumerate(oracle()):
            if t:
                assert trace[pos] == f"evaluated,{t},{count}"
                pos += 1
                counts.append(count)
            assert trace[pos] == f"tick,{t},{len(grid)}"
            pos += 1
            rows = expected_rows(grid)
            actual = [tuple(map(int,line.split(","))) for line in trace[pos:pos+len(rows)]]
            assert actual == rows, t
            pos += len(rows)
            atlas = pathlib.Path(f"{prefix}{t:02d}.ppm")
            rgb = bytearray(512*512*3)
            for (x,y,z),(a,b) in grid.items():
                x,y,z = x+31,y+31,z+31
                j = 3*((y+64*(z//8))*512+x+64*(z%8))
                rgb[j:j+3] = bytes((a,b,255))
            assert atlas.read_bytes() == header+rgb, t
        assert pos == len(trace)
        assert sum(counts) == 31024 and len(grid) == 4426
        final = pathlib.Path(f"{prefix}22.ppm")
        standalone = subprocess.check_output([exe,"--decode",str(final)],text=True)
        assert [tuple(map(int,line.split(","))) for line in standalone.splitlines()] == expected_rows(grid)
        bad = pathlib.Path(tmp)/"bad.ppm"
        raw = final.read_bytes()
        for malformed in (raw[:-1], raw+b"x", header+bytes((0,0,255))+raw[len(header)+3:]):
            bad.write_bytes(malformed)
            result = subprocess.run([exe,"--decode",str(bad)],capture_output=True)
            assert result.returncode != 0
        print("PASS: all 23 states, 22 candidate counts, 23 RGB atlases and malformed-input rejection")

if __name__ == "__main__":
    main()
