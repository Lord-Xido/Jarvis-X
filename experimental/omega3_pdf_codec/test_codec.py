"""JXPDF001 conformance tests using temporary synthetic documents only."""

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ENGINE = Path(sys.argv[1] if len(sys.argv) > 1 else "./jxpdf").resolve()
LAST = "9" * 3000
BASE = "9" * 2999 + "6"  # Four document pages end at 10^3000 - 1.


def run(*args):
    return subprocess.run(
        [ENGINE, *map(str, args)], capture_output=True, timeout=90, check=False
    )


def ok(*args):
    result = run(*args)
    if result.returncode:
        raise AssertionError(result.stderr.decode(errors="replace"))
    return json.loads(result.stdout)


def seal(core):
    return core + hashlib.sha256(core).digest()


def render_reference(source, index, prefix):
    page = str(index + 1)
    subprocess.run(
        [
            "pdftoppm", "-f", page, "-l", page, "-scale-to", "512",
            "-singlefile", source, prefix,
        ],
        check=True,
        timeout=60,
    )
    return prefix.with_suffix(".ppm").read_bytes()


class Codec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.pdf = cls.root / "source file.pdf"
        cls.archive = cls.root / "cache.jxpdf"
        ok("fractal", cls.pdf)
        cls.receipt = ok("encode", cls.pdf, cls.archive, 4, BASE)
        cls.data = cls.archive.read_bytes()

    def reject(self, *args, message=b"JXPDF:"):
        result = run(*args)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(message, result.stderr)

    def test_seeded_selftest(self):
        self.assertEqual(ok("selftest"), {"passed": True, "selftest_checks": 1112})

    def test_interleaved_address_oracle(self):
        for page in ("000", "123004005006", "1000000000", BASE, LAST):
            digits = page.zfill(3000)
            groups = [digits[i:i + 3] for i in range(0, 3000, 3)][::-1]
            result = ok("map", page)
            self.assertTrue(result["roundtrip"])
            for k, axis in enumerate("xyz"):
                expected = "".join(groups[k::3][::-1]).lstrip("0") or "0"
                self.assertEqual(result[axis], expected)
        for bad in ("", "-1", "1.5", "1" + "0" * 3000):
            self.reject("map", bad)

    def test_replay_and_exact_source(self):
        replay = self.root / "again.jxpdf"
        restored = self.root / "restored.pdf"
        self.assertEqual(ok("encode", self.pdf, replay, 4, BASE), self.receipt)
        self.assertEqual(replay.read_bytes(), self.data)
        self.assertEqual(self.data[:8], b"JXPDF001")
        self.assertEqual(self.data, seal(self.data[:-32]))
        self.assertEqual(self.receipt["codec_proposals"], 2049)
        self.assertEqual(self.receipt["bricks"], 256)
        verified = ok("verify", self.archive)
        self.assertEqual(verified["virtual_base"], BASE)
        self.assertEqual(verified, ok("decode", self.archive, restored))
        self.assertEqual(restored.read_bytes(), self.pdf.read_bytes())
        self.assertEqual(verified["pdf_sha256"], hashlib.sha256(self.pdf.read_bytes()).hexdigest())

    def test_all_rasters_match_independent_render(self):
        ppm = self.root / "actual.ppm"
        for k in range(4):
            ok("page", self.archive, k, ppm)
            expected = render_reference(self.pdf, k, self.root / "ref")
            self.assertEqual(ppm.read_bytes(), expected)
        self.reject("page", self.archive, 4, ppm)
        self.assertEqual(ppm.read_bytes(), expected)

    def test_partial_last_brick_and_uncached_source(self):
        source = self.root / "eight.pdf"
        subprocess.run(
            ["pdfunite", self.pdf, self.pdf, source], check=True, timeout=60
        )
        archive = self.root / "partial.jxpdf"
        receipt = ok("encode", source, archive, 5, 12)
        self.assertEqual(receipt["pdf_pages"], 8)
        self.assertEqual(receipt["raster_pages"], 5)
        self.assertEqual(receipt["bricks"], 512)
        output = self.root / "final.ppm"
        ok("page", archive, 4, output)
        self.assertEqual(output.read_bytes(), render_reference(source, 4, self.root / "fifth"))
        self.reject("page", archive, 5, output)
        restored = self.root / "eight-restored.pdf"
        ok("decode", archive, restored)
        self.assertEqual(restored.read_bytes(), source.read_bytes())

    def test_invalid_arguments_and_range_preserve_output(self):
        out = self.root / "keep.jxpdf"
        out.write_bytes(b"committed")
        for count in ("0", "17", "4x", "-1", "4294967297"):
            self.reject("encode", self.pdf, out, count)
        self.reject("encode", self.pdf, out, 1, LAST, message=b"range overflow")
        self.reject("encode", self.pdf, self.pdf, message=b"aliases input")
        self.reject("decode", self.archive, self.archive, message=b"aliases input")
        bad = self.root / "invalid.pdf"
        bad.write_bytes(b"not a document")
        self.reject("encode", bad, out)
        self.assertEqual(out.read_bytes(), b"committed")
        self.assertFalse(list(self.root.glob("*.tmp.*")))

    def test_faults_and_rollback(self):
        out = self.root / "keep.pdf"
        out.write_bytes(b"previous state")
        bad = self.root / "bad.jxpdf"
        core = self.data[:-32]
        base_len = struct.unpack_from("<I", core, 20)[0]
        offset = 24 + base_len
        mode, raw, stored = struct.unpack_from("<III", core, offset)
        end = offset + 44 + stored
        self.assertIn(mode, (0, 1))
        self.assertEqual(raw, self.pdf.stat().st_size)
        changed = bytearray(core)
        changed[offset + 12] ^= 1  # Inner document digest only.
        invalid = [
            (self.data[:16], b"archive size"),
            (self.data[:-1], b"archive SHA-256"),
            (seal(core + b"x"), b"trailing bytes"),
            (seal(changed), b"block SHA-256"),
            (seal(core[:16] + struct.pack("<I", 17) + core[20:]), b"header bounds"),
            (seal(core[:end] + bytes(4) + core[end + 4:]), b"raster bounds"),
        ]
        # A second byte after a complete zlib stream must not be silently ignored.
        brick = end + 4 * 40 + 4
        for _ in range(256):
            mode, raw, stored = struct.unpack_from("<III", core, brick)
            stop = brick + 44 + stored
            if mode != 0 and stored + 1 < raw:
                bad_stream = bytearray(core)
                struct.pack_into("<I", bad_stream, brick + 8, stored + 1)
                bad_stream[stop:stop] = b"x"
                invalid.append((seal(bad_stream), b"invalid zlib block"))
                break
            brick = stop
        else:
            self.fail("expected a compressed brick")
        for blob, reason in invalid:
            with self.subTest(reason=reason):
                bad.write_bytes(blob)
                self.reject("decode", bad, out, message=reason)
                self.assertEqual(out.read_bytes(), b"previous state")


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
