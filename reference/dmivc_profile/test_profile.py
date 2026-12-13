import os
from pathlib import Path
import struct
import unittest
from hashlib import sha256
from dmivc_profile import inspect, morton, unmorton, scalar_oracle, stage


def seal(body): return body + sha256(body).digest()


def fixture(code):
    # Synthetic nested envelope for structural-only tests, not a native ANN checkpoint.
    ann = seal(b'DMIVE01\0' + struct.pack('<5I2Q',1,10**9,128,64,3,1000,0) + bytes(64))
    body = b'DMIVC01!' + struct.pack('<IQQQB16QI',10**9,1000,0,0,0,*([0]*16),len(code))
    body += b''.join(struct.pack('<4BQ',*i) for i in code)
    return seal(body + struct.pack('<II',0,len(ann)) + ann)


class ProfileTests(unittest.TestCase):
    def test_geometry(self):
        for q in [(0,0,0),(999999999,)*3,(42,12345,98765)]:
            self.assertEqual(unmorton(morton(q)),q)
        with self.assertRaises(ValueError): morton((10**9,0,0))
        with self.assertRaises(ValueError): unmorton((0,0,1<<26))

    def test_scalar(self):
        data = fixture([(0,0,0,0,19),(0,1,0,0,23),(2,2,0,1,0),(19,0,0,0,0)])
        result = scalar_oracle(inspect(data),4)
        self.assertEqual(result[:3],(4,4,True))
        self.assertEqual(result[3][2],42)
        with self.assertRaises(ValueError): inspect(data[:-1]+bytes([data[-1]^1]))
        with self.assertRaises(ValueError): inspect(fixture([(12,0,0,0,10)]))
        with self.assertRaises(ValueError): scalar_oracle(inspect(fixture([(5,0,0,1,0)])),1)

    @unittest.skipUnless(os.getenv('DMIVC_EXE') and os.getenv('DMIVC_IMAGE'),'external native fixture not supplied')
    def test_native(self):
        data=Path(os.environ['DMIVC_IMAGE']).read_bytes()
        candidate=stage(os.environ['DMIVC_EXE'],data,1000)
        result=inspect(candidate.payload)
        self.assertEqual((result.ticks,result.registers[8:11],result.ann_epoch),(416,(5050,5050,0xff0000),18))
        self.assertEqual(dict(result.memory)[morton((999999999,)*3)],5050)

if __name__ == '__main__': unittest.main()
