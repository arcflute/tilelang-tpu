# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Small binary16 fixtures for CPU checks of row routing and tie cases."""
from itertools import product
from struct import pack, unpack
import unittest


def fixture(rows):
    a, b = [], []
    for r, tile, col in product(range(4), range(2), range(32)):
        i = r * 16 + col
        if col >= 16:
            sign = (-1) ** (col // 4 + tile)
            x, y = sign * (1 + (col + tile) % 4 / 1024), sign / 2048
        elif rows:
            x, y = (10 + i / 64, 20 + i / 64) if tile else (1 + i / 128, 2 + i / 64)
        else:
            x, y = (10 + r / 4, 20 + col / 32) if tile else (1 + col / 32, 2 + r / 8)
        a.append(x)
        b.append(y)
    return a, b


def detected(src, other, t):
    def add(row, donor):
        off = t * 32
        return pack('<32e', *(src[donor * 64 + off + i] + other[row * 64 + off + i]
                               for i in range(32)))
    reference = [add(i, i) for i in range(4)]
    return sum(any(add(i, j) != reference[i] for i, j in enumerate(mapping))
               for mapping in product(range(4), repeat=4) if mapping != tuple(range(4)))


class RowRouting(unittest.TestCase):
    def test_row_substitution(self):
        for rows, expect in [(False, [0, 255, 255, 0]), (True, [255] * 4)]:
            a, b = fixture(rows)
            self.assertEqual([detected(x, y, tile) for tile in range(2)
                              for x, y in ((a, b), (b, a))], expect)

    def test_tie_positions(self):
        a, b = fixture(True)
        for i, (x, y) in enumerate(zip(a, b)):
            nearest = unpack('<e', pack('<e', x + y))[0]
            if i % 32 < 16:
                self.assertEqual(x + y, nearest)
            else:
                self.assertEqual(abs(nearest - (x + y)), 1 / 2048)
                self.assertEqual(int(nearest * 1024) % 2, 0)
