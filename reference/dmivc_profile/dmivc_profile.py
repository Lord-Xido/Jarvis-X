"""DMIVC/1 checkpoint adapter; shadow execution only, trusted local interpreter."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import struct
import subprocess
import tempfile

N = 10**9
MAX_FILE = 16 * 1024**2
MASK = 2**64 - 1


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def morton(xyz):
    require(len(xyz) == 3 and all(type(v) is int and 0 <= v < N for v in xyz), 'coordinate')
    k = sum(((v >> i) & 1) << (3*i+a) for a, v in enumerate(xyz) for i in range(30))
    return tuple((k >> (32*i)) & 0xffffffff for i in range(3))


def unmorton(words):
    k = sum(v << (32*i) for i, v in enumerate(words))
    require(k < 2**90, 'reserved address bits')
    xyz = tuple(sum(((k >> (3*i+a)) & 1) << i for i in range(30)) for a in range(3))
    require(morton(xyz) == words, 'address')
    return xyz


@dataclass(frozen=True)
class Image:
    pc: int
    ticks: int
    halted: bool
    registers: tuple
    code: tuple
    memory: tuple
    ann_epoch: int
    ann: bytes


def inspect(data):
    require(type(data) is bytes and 32 < len(data) <= MAX_FILE, 'image size')
    body, checksum = data[:-32], data[-32:]
    require(sha256(body).digest() == checksum and body[:8] == b'DMIVC01!', 'envelope')
    p = 8
    def take(fmt):
        nonlocal p
        fmt = '<' + fmt
        n = struct.calcsize(fmt)
        require(p+n <= len(body), 'truncated image')
        vals = struct.unpack_from(fmt, body, p)
        p += n
        return vals
    n, dt, pc, ticks, halted = take('IQQQB')
    require((n, dt) == (N, 1000) and halted in (0,1), 'profile')
    regs = take('16Q')
    count, = take('I')
    require(1 <= count <= 4096, 'program size')
    code = tuple(take('4BQ') for _ in range(count))
    for op,a,b,c,k in code:
        require(op < 20 and max(a,b,c) < 16, 'instruction')
        require(op not in (12,13) or k < count, 'jump')
        require(op != 17 or 1 <= k <= 12, 'workers')
    require(pc < count or (halted and pc == count), 'pc')
    count, = take('I')
    require(count <= 100000, 'memory size')
    rows = []
    for _ in range(count):
        *words, v = take('3IQ')
        key = tuple(words)
        unmorton(key)
        require(v != 0 and (not rows or rows[-1][0] < key), 'memory order')
        rows.append((key,v))
    count, = take('I')
    ann = body[p:]
    require(count == len(ann) and 100 < count < 200000, 'ANN size')
    require(ann[:8] == b'DMIVE01\0' and sha256(ann[:-32]).digest() == ann[-32:], 'ANN envelope')
    version, edge, w,h,d, clock, epoch = struct.unpack_from('<5I2Q',ann,8)
    require((version,edge,w,h,d,clock) == (1,N,128,64,3,1000), 'ANN profile')
    # Native interpreter validates nested codec, coefficients and epoch limits.
    return Image(pc,ticks,bool(halted),regs,code,tuple(rows),epoch,ann)


def scalar_oracle(image, gas):
    """Independent arithmetic/RAM oracle; stops before ANN or RGB."""
    r, mem = list(image.registers), dict(image.memory)
    pc, ticks, halted = image.pc,image.ticks,image.halted
    for _ in range(gas):
        if halted:
            break
        op,a,b,c,k = image.code[pc]
        if op in (16,17):
            return None
        nxt = pc+1
        if op == 0: r[a] = k
        elif op == 1: r[a] = r[b]
        elif op == 2: r[a] = (r[b]+r[c]) & MASK
        elif op == 3: r[a] = (r[b]-r[c]) & MASK
        elif op == 4: r[a] = (r[b]*r[c]) & MASK
        elif op in (5,6):
            require(r[c] != 0, 'divide zero')
            r[a] = r[b]//r[c] if op == 5 else r[b]%r[c]
        elif op == 7: r[a] = r[b]^r[c]
        elif op == 8: r[a] = r[b]&r[c]
        elif op == 9: r[a] = r[b]|r[c]
        elif op == 10:
            require(r[c] < 64, 'shift range')
            r[a] = (r[b]<<r[c]) & MASK
        elif op == 11: r[a] = int(r[b]<r[c])
        elif op == 12 or (op == 13 and r[a]): nxt = k
        elif op in (14,15):
            key = morton(tuple(r[b:b+3]))
            if op == 14: r[a] = mem.get(key,0)
            elif r[a]:
                require(key in mem or len(mem)<100000,'memory limit')
                mem[key] = r[a]
            else: mem.pop(key,None)
        elif op == 19: halted = True
        require(ticks < MASK and (halted or nxt < len(image.code)), 'execution bounds')
        ticks += 1
        pc = nxt
    return pc,ticks,halted,tuple(r),tuple(sorted(mem.items()))


@dataclass(frozen=True)
class Candidate:
    parent: str
    payload: bytes
    receipt: tuple


def stage(executable, initial, gas):
    """Run trusted local DMIVC binary twice and split replay, no live state writes."""
    require(type(gas) is int and 1 <= gas <= 1000000, 'gas')
    before = inspect(initial)
    executable = Path(executable).resolve(strict=True)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        src = root/'initial.bin'
        src.write_bytes(initial)
        def run(source, target, budget):
            subprocess.run([str(executable),'run',str(source),str(target),str(budget)],
                           cwd=root, check=True, timeout=60, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
            require(target.stat().st_size <= MAX_FILE, 'output size')
            data = target.read_bytes()
            inspect(data)
            return data
        a = run(src,root/'a.bin',gas)
        b = run(src,root/'b.bin',gas)
        require(a == b, 'repeat mismatch')
        if gas > 1:
            half = gas//2
            run(src,root/'partial.bin',half)
            require(run(root/'partial.bin',root/'resume.bin',gas-half) == a,'resume mismatch')
        require(src.read_bytes() == initial,'input mutated')
    after = inspect(a)
    require(after.code == before.code and before.ticks <= after.ticks <= before.ticks+gas,
            'execution scope')
    require(before.ann_epoch <= after.ann_epoch <= before.ann_epoch+32,'ANN epoch scope')
    oracle = scalar_oracle(before,gas)
    if oracle is not None:
        require(oracle == (after.pc,after.ticks,after.halted,after.registers,after.memory)
                and before.ann == after.ann,'scalar oracle mismatch')
    return Candidate(digest(initial),a,(
        ('profile','DMIVC/1'), ('repeat','PASS'), ('resume','PASS' if gas>1 else 'NOT_APPLICABLE'),
        ('scalar_oracle','PASS' if oracle is not None else 'NOT_IMPLEMENTED_FOR_MIXED_PROGRAM'),
        ('ann_independent','NOT_IMPLEMENTED'), ('external_evidence','NOT_APPLICABLE'),
        ('candidate_sha256',digest(a))))
