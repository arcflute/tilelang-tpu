# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Offline consumer for dense FP16 binary benchmarks. No runtime dependencies."""
import hashlib
import struct
from bisect import bisect_left


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def ticks(word):
    """Exact integer in units of the smallest binary16 subnormal."""
    e, m = divmod(word & 32767, 1024)
    require(e < 31, 'nonfinite')
    return (-1 if word & 32768 else 1) * (((1024 + m) << (e - 1)) if e else m)


def reference(op, left, right):
    require(op in ('add', 'sub', 'mul'), 'operator')
    require(len(left) == len(right) > 0 and len(left) % 2 == 0, 'operands')
    scale = (1 << 24) if op == 'mul' else 1
    lattice = [ticks(i) * scale for i in range(0x7c00)]
    out = {mode: bytearray() for mode in ('RNE', 'RTZ', 'RUP', 'RDN')}
    for (a,), (b,) in zip(struct.iter_unpack('<H', left), struct.iter_unpack('<H', right), strict=True):
        x, y = ticks(a), ticks(b)
        z = {'add': x + y, 'sub': x - y, 'mul': x * y}[op]
        require(x and y and z, 'zero outside benchmark contract')
        j = bisect_left(lattice, abs(z))
        require(j < len(lattice), 'overflow')
        i = j if lattice[j] == abs(z) else j - 1
        require(i >= 1024, 'underflow')
        r = min((i, j), key=lambda n: (abs(abs(z) - lattice[n]), n & 1))
        for dst, val in zip(out.values(), (r, i, i if z < 0 else j, j if z < 0 else i), strict=True):
            dst.extend(struct.pack('<H', val | (0x8000 if z < 0 else 0)))
    return {k: bytes(v) for k, v in out.items()}


def windows(bases, block, rows, cols, tile):
    require(all(type(i) is int and 0 < i <= 4096 for i in (rows, cols, tile))
            and cols % tile == 0, 'geometry')
    require(len(bases) == 3 and type(block) is bytes and len(block) == 24, 'ABI')
    size = 2 * rows * cols
    seen = []
    spans = []
    for role, base, ptr in zip('ABC', bases, struct.unpack('<3Q', block), strict=True):
        end = base + size + 256
        require(type(base) is int and base > 0 and not base % 128 and ptr == base + 128
                and end <= 1 << 48, 'direct pointer')
        require(all(end <= x or base >= y for x, y in seen), 'frame alias')
        seen.append((base, end))
        for row in range(rows):
            for col in range(0, cols, tile):
                lo = ptr + 2 * (row * cols + col)
                require(ptr <= lo < lo + 2 * tile <= end - 128, 'bad span')
                spans.append((role, row, col // tile, lo, lo + 2 * tile))
    return spans


def readback(op, sent, rx, left, right):
    require(len(sent) == len(rx) == 3 and all(
        type(b) is bytes and len(b) == len(left) + 256 for b in (*sent, *rx)), 'frames')
    expected = reference(op, left, right)['RNE']
    require([b[128:-128] for b in sent] ==
            [left, right, b'\0\x7e' * (len(left) // 2)], 'upload')
    require(rx[0] == sent[0] and rx[1] == sent[1], 'inputs')
    for before, after in zip(sent, rx, strict=True):
        require(before[:128] == after[:128] and before[-128:] == after[-128:], 'guard')
    for i, (a, b) in enumerate(zip(struct.iter_unpack('<H', expected),
                                    struct.iter_unpack('<H', rx[2][128:-128]), strict=True)):
        require(b[0] != 0x7e00, f'sentinel at {i}')
        require(a == b, f'element {i} expected {a[0]:04x} observed {b[0]:04x}')
    return hashlib.sha256(expected).hexdigest()
