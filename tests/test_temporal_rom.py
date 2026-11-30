import unittest

from jarvisx import temporal_rom as rom


class TemporalTests(unittest.TestCase):
    def test_full_delta_resize(self):
        a = bytes(100)
        b = a[:40] + b"\xff" + a[41:]
        states = [a, b, b, b"new", b""]
        wire = rom.encode(states)
        decoded = list(rom.decode(wire))
        self.assertEqual([x[1] for x in decoded], states)
        self.assertEqual(rom.payload(a, b)[0], 1)
        self.assertEqual(rom.payload(b, b"new")[0], 0)
        self.assertEqual(list(rom.decode(wire, decoded[-1][2])), decoded)

    def test_reject_damage(self):
        wire = rom.encode([bytes(100), b"a" * 100])
        for broken in (wire[:-1], wire + b"x", wire[:60] + bytes([wire[60] ^ 1]) + wire[61:]):
            with self.assertRaises(ValueError):
                list(rom.decode(broken))
        with self.assertRaises(ValueError):
            list(rom.decode(wire, bytes(32)))
        with self.assertRaises(ValueError):
            list(rom.decode(wire, verifier=lambda old, new: old is None))

    def test_empty_and_limit(self):
        with self.assertRaises(ValueError):
            rom.encode([])
        with self.assertRaises(ValueError):
            rom.encode([bytes(rom.MAX_STATE + 1)])
