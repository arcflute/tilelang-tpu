# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Synthetic profile fragments with independent producer and reader faults."""
import unittest
import rv_scan_table as tc


def make(reg):
    # Two polynomial consumers of the same local coefficient table.
    table = (0x2000 << 48) + 1024
    shape = (1 << 48) + (64 << 32) + (1 << 16) + 10
    poly = (172 << 52) | (96 << 20) | 0x305b0000305b
    op = poly | (10 << 47) | (10 << 39) | (reg << 7)
    return [(0xa40c05b, (1 << 64)-1), (0xe00c05b+128*reg, table),
            (0xe30c05b+128*reg, shape), (0xeb0c05b+128*reg, 0),
            (0xe00c05b+1280, table+128), (0xe30c05b+1280, shape),
            (op, None), (op, None)]


class Table(unittest.TestCase):
    def test_reassigned_destination(self):
        for reg in (8, 9, 31):
            rows = make(reg)
            self.assertEqual(tc._binding(rows, reg, 1024, 1), rows[:3]+rows[4:])

    def test_bad_placement_or_overwrite(self):
        rows = make(9)
        for pos, change in [(1, 64), (2, 1), (3, 128), (4, -128), (6, 128)]:
            data = list(rows)
            word, val = data[pos]
            data[pos] = (word + change, val) if pos in (3, 6) else (word, val + change)
            with self.assertRaises(ValueError):
                tc._binding(data, 9, 1024, 1)
        for data in (rows[:-1], rows[:7]+[rows[3]]+rows[7:],
                     rows[:7]+[(rows[1][0], rows[1][1]+64)]+rows[7:]):
            with self.assertRaises(ValueError):
                tc._binding(data, 9, 1024, 1)
