"""Bounded GIF-ROM temporal checkpoint interchange; no embedded code execution."""
import argparse
import hashlib
import os
import struct
import tempfile
from pathlib import Path

HEADER = b'GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff'
TAG = b'\x21\xff\x0bJXSTATE0001'
IMAGE = b'\x21\xf9\x04\x00\x02\x00\x00\x00\x2c\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x44\x01\x00'
MAX_STATE = 4 * 1024 * 1024
MAX_FILE = 64 * 1024 * 1024
MAX_FRAMES = 1200
PREFIX = struct.Struct('<4sIBI32s32s')


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).digest()


def payload(previous, current):
    # Canonical sparse XOR: strictly increasing uint32 offset + uint8 XOR.
    if previous is not None and len(previous) == len(current):
        delta = bytearray()
        for i, (a, b) in enumerate(zip(previous, current)):
            if a != b:
                delta.extend(struct.pack('<IB', i, a ^ b))
                if len(delta) >= len(current):
                    return 0, current
        if len(delta) < len(current):
            return 1, bytes(delta)
    return 0, current


def blocks(data):
    return b''.join(bytes([len(data[i:i+255])]) + data[i:i+255]
                    for i in range(0, len(data), 255)) + b'\x00'


def encode(states):
    out = bytearray(HEADER)
    previous, parent, count = None, bytes(32), 0
    for current in states:
        check(isinstance(current, bytes) and len(current) <= MAX_STATE, 'state budget')
        check(count < MAX_FRAMES, 'frame budget')
        mode, body = payload(previous, current)
        record = PREFIX.pack(b'JXT1', count, mode, len(current), parent, sha(current)) + body
        parent = sha(record)
        out.extend(TAG + blocks(record + parent) + IMAGE)
        check(len(out) < MAX_FILE, 'file budget')
        previous, count = current, count + 1
    check(count > 0, 'empty stream')
    return bytes(out) + b'\x3b'


def decode(data, expected_root=None, verifier=None):
    """Yield verified (index, bytes, record digest); exhaust before trusting lineage.

    verifier(previous, candidate) is optional application semantics, not authorization.
    expected_root is a trusted external final record digest, not an embedded claim.
    """
    check(len(data) <= MAX_FILE and data.startswith(HEADER), 'header/file budget')
    pos, index, previous, parent = len(HEADER), 0, None, bytes(32)

    def take(n):
        nonlocal pos
        check(0 <= n <= len(data) - pos, 'truncated')
        part = data[pos:pos+n]
        pos += n
        return part

    while True:
        marker = take(1)
        if marker == b'\x3b':
            break
        check(index < MAX_FRAMES and marker + take(len(TAG)-1) == TAG, 'frame/profile')
        wire = bytearray()
        while True:
            n = take(1)[0]
            if not n:
                break
            check(len(wire) + n <= MAX_STATE + PREFIX.size + 32, 'record budget')
            wire.extend(take(n))
        check(len(wire) >= PREFIX.size + 32, 'record size')
        record, digest = bytes(wire[:-32]), bytes(wire[-32:])
        check(sha(record) == digest, 'record hash')
        magic, seq, mode, size, prior, state_hash = PREFIX.unpack_from(record)
        check(magic == b'JXT1' and seq == index and prior == parent and size <= MAX_STATE, 'lineage')
        body = record[PREFIX.size:]
        if mode == 0:
            current = body
        else:
            check(mode == 1 and previous is not None and len(previous) == size and len(body) % 5 == 0, 'delta shape')
            buf, last = bytearray(previous), -1
            for offset, value in struct.iter_unpack('<IB', body):
                check(last < offset < size and value != 0, 'delta coordinate')
                buf[offset] ^= value
                last = offset
            current = bytes(buf)
        check(len(current) == size and sha(current) == state_hash, 'state integrity')
        check(payload(previous, current) == (mode, body), 'noncanonical record')
        check(take(len(IMAGE)) == IMAGE, 'preview profile')
        if verifier is not None:
            check(verifier(previous, current), 'application verifier rejected candidate')
        yield index, current, digest
        index, previous, parent = index + 1, current, digest
    check(index > 0 and pos == len(data), 'trailer')
    if expected_root is not None:
        check(parent == expected_root, 'external root mismatch')


def bounded_read(path, cap):
    with open(path, 'rb') as source:
        data = source.read(cap + 1)
    check(len(data) <= cap, 'input budget')
    return data


def atomic_write(path, data):
    dest = Path(path)
    # Atomic same-directory replacement; caller controls destination.
    fd, temp = tempfile.mkstemp(dir=dest.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, dest)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    pack = sub.add_parser('pack')
    pack.add_argument('output')
    pack.add_argument('snapshots', nargs='+')
    verify = sub.add_parser('verify')
    verify.add_argument('input')
    verify.add_argument('--root')
    verify.add_argument('--recover-last')
    args = parser.parse_args()
    if args.action == 'pack':
        wire = encode(bounded_read(p, MAX_STATE) for p in args.snapshots)
        for index, state, digest in decode(wire):
            pass
        atomic_write(args.output, wire)
    else:
        wire = bounded_read(args.input, MAX_FILE)
        root = bytes.fromhex(args.root) if args.root else None
        for index, state, digest in decode(wire, root):
            pass
        if args.recover_last:
            atomic_write(args.recover_last, state)
    print(f'frames={index+1} root={digest.hex()} structural_integrity=PASS')


if __name__ == '__main__':
    main()
