# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""CPU-only use-site checks for the unrolled RV exponential expansion."""
import unittest
from dataclasses import replace

import rv_scan_operands as scan


def events(aux_index=3, shift=23):
    writes = []
    constants = dict(scan._EXP_RHS_V8)
    for index, ((group, op), (rounding, sat)) in enumerate(zip(scan._EXP, scan._EXP_MODES_V8, strict=True)):
        writes.extend([(0xa50c05b, rounding), (0xa00c05b, sat)])
        if index in constants:
            writes.append((0xe10c05b, constants[index]))
        word = (group << 52) | (op << 20) | 0x305b0000305b
        if index == 9:
            writes.append((0xe10c05b + 128 * aux_index, (0x2800 << 48) + shift))
            word |= aux_index << 15
        writes.append((word, None))
    return list(scan._decode(writes))


class Expansion(unittest.TestCase):
    def test_scalar_renaming_and_reaching_definition(self):
        for register in range(1, 8):
            scan._check_exp_profile(events(register))
            with self.assertRaisesRegex(ValueError, "auxiliary"):
                scan._check_exp_profile(events(register, 22))

    def test_transient_changes(self):
        original = events()
        for i, event in enumerate(original):
            for field in (0, 1):
                mode = list(event.mode)
                mode[field] ^= 1
                with self.assertRaisesRegex(ValueError, "mode"):
                    scan._check_exp_profile(original[:i] + [replace(event, mode=tuple(mode))] + original[i+1:])
        for i in (0, 2, 4, 7, 8, 9):
            with self.assertRaisesRegex(ValueError, "scalar"):
                scan._check_exp_profile(original[:i] + [replace(original[i], right=None)] + original[i+1:])

    def test_unknown_sequence(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            scan._check_exp_profile(events()[:-1])


if __name__ == "__main__":
    unittest.main()
