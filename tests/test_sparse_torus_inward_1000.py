"""Bounded 1 TiB virtual torus round-trip verifier. Python 3 stdlib only.
This verifies sampled data, not all 1 TiB; XOR is NOT encryption.
"""
import hashlib
import random
import unittest
from collections import OrderedDict

SPACE = 1 << 40
PAGE = 4096
SIDE = 1 << 14  # 2^14 x 2^13 x 2^13 = 2^40
Y_SIDE = 1 << 13

def xyz(a):
    if not 0 <= a < SPACE:
        raise ValueError("address outside 1 TiB")
    return (a % SIDE, (a // SIDE) % Y_SIDE, a // (SIDE * Y_SIDE))

def address(x, y, z):
    if not (0 <= x < SIDE and 0 <= y < Y_SIDE and 0 <= z < Y_SIDE):
        raise ValueError("3D coordinate outside torus")
    return x + SIDE * (y + Y_SIDE * z)

def backing(a):
    v = a ^ (a >> 17) ^ (a >> 37)
    v ^= v >> 13
    v = (v * 0x9e3779b1) & 0xffffffff
    return (v ^ (v >> 16)) & 255

class Sparse:
    def __init__(self, cap=4):
        self.cap = cap
        self.cache = OrderedDict()
        self.dirty_backing = {}  # demo only: persistent within process, not disk
        self.evictions = 0

    def page(self, namespace, index):
        key = (namespace, index)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if len(self.cache) >= self.cap:
            old, data = self.cache.popitem(last=False)
            self.dirty_backing[old] = bytes(data)
            self.evictions += 1
        base = index * PAGE
        data = bytearray(self.dirty_backing[key]) if key in self.dirty_backing else bytearray(backing(base+i) for i in range(PAGE))
        self.cache[key] = data
        return data

    def read(self, namespace, a, n):
        if a < 0 or n < 0 or a+n > SPACE:
            raise ValueError("read out of bounds")
        result = bytearray()
        while n:
            index, offset = divmod(a, PAGE)
            count = min(n, PAGE-offset)
            result.extend(self.page(namespace, index)[offset:offset+count])
            a += count
            n -= count
        return bytes(result)

    def write(self, namespace, a, data):
        if a < 0 or a+len(data) > SPACE:
            raise ValueError("write out of bounds")
        for b in data:
            index, offset = divmod(a, PAGE)
            self.page(namespace, index)[offset] = b
            a += 1

def codec(data, seed, decode=False):
    rng = random.Random(seed)
    prev = 0
    out = bytearray()
    for b in data:
        k = rng.randrange(256)
        v = b ^ k ^ prev
        out.append(v)
        prev = b if decode else v
    return bytes(out)

def run(iterations=1000):
    ram = Sparse(cap=4)
    rng = random.Random(0xC0DE)
    chain = bytes(32)
    verified = 0
    for t in range(iterations):
        # Deterministic positions span all 1 TiB, with bounded 128-byte samples.
        a = rng.randrange(0, SPACE-128)
        x, y, z = xyz(a)
        assert address(x, y, z) == a
        payload = bytes(rng.randrange(256) for _ in range(128))
        ram.write("source", a, payload)
        original = ram.read("source", a, 128)
        seed = int.from_bytes(chain[:8], "little") ^ t
        encoded = codec(original, seed)
        ram.write("encoded", a, encoded)
        decoded = codec(ram.read("encoded", a, 128), seed, decode=True)
        assert decoded == original == payload, f"round trip failed at iteration {t}"
        chain = hashlib.sha256(chain + a.to_bytes(8, "little") + encoded).digest()
        verified += 1
    # Explicit corruption test: altered ciphertext must not match the original.
    bad = bytearray(encoded)
    bad[0] ^= 1
    assert codec(bad, seed, decode=True) != original
    # Dirty-page eviction / reload verification.
    ram.write("source", 0, b"persist")
    for j in range(10):
        ram.read("source", (j+1)*PAGE, 1)
    assert ram.read("source", 0, 7) == b"persist"
    return dict(iterations=verified, evictions=ram.evictions, digest=chain.hex(),
                corruption_detected=True, dirty_reload=True, scope="128,000 sampled bytes, not full 1 TiB")

class Checks(unittest.TestCase):
    def test_inward_1000(self):
        self.assertEqual(run()["iterations"], 1000)
    def test_boundaries(self):
        for a in (0, PAGE-1, PAGE, SPACE//2, SPACE-1):
            self.assertEqual(address(*xyz(a)), a)
        with self.assertRaises(ValueError):
            xyz(SPACE)
        with self.assertRaises(ValueError):
            Sparse().write("source", SPACE-1, b"ab")
    def test_codec(self):
        for n in (0, 1, 128, 4096):
            p = bytes(i % 256 for i in range(n))
            self.assertEqual(codec(codec(p, 42), 42, True), p)

if __name__ == "__main__":
    print(run())
    unittest.main()
