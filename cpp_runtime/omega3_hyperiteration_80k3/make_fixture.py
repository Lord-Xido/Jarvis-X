"""Generate a deterministic RGB PNG with no external Python dependencies."""
import struct
import sys
import zlib
from pathlib import Path


def chunk(kind, payload):
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    )


def main():
    w, h = 96, 64
    raw = b"".join(
        b"\0"
        + bytes(
            v
            for x in range(w)
            for v in (x * 255 // (w - 1), y * 255 // (h - 1), (x ^ y) * 255 // 127)
        )
        for y in range(h)
    )
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    Path(sys.argv[1]).write_bytes(png)


if __name__ == "__main__":
    main()
