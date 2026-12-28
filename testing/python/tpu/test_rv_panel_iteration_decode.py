# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Synthetic operands for the independent NT path reader."""
import unittest

from rv_panel_iteration_decode import recover, validate_cut


def fixture():
    # Two M rows of tiles, five N turns, two global column partitions.
    bases = [1 << 26, 2 << 26, 3 << 26]
    buffers = {'X0': 256, 'X3': 256, 'W1': 256, 'acc0_0': 256, 'acc1_0': 256,
               'out': 256, 'W1_v1': 256}
    problem = dict(bank_count=4, bank_size=1024, alignment=64, capacity=4096,
                   buffer_count=len(buffers), buffers=[dict(name=k, size=v) for k, v in buffers.items()])
    addr = {k: 256*i for i, k in enumerate(buffers)}
    args = (0, [128, 640, 128], [64, 64, 128], [1, 2], [2, 1], 2, addr, problem, 2, bases)
    rows = [['cfg_lanemask', (1 << 64)-1]]

    def tensor(reg, ptr, m, n, dtype=1):
        rows.extend([['cfgtr', reg, (dtype << 60)+ptr],
                     ['cfgtr_shape', reg, (1 << 48)+(m << 32)+(1 << 16)+n]])

    def transfer(gr, tr, tensor, offset, m, n):
        width = [128, 128, 640][tensor]
        size = [128, 640, 128][tensor]*width
        rows.extend([['cfggr', gr, (0x1030 << 48)+bases[tensor]+offset],
                     ['cfggr_shape', gr, (1 << 48)+(m << 32)+(1 << 16)+n],
                     ['cfggr_ncstride', gr, (size << 32)+width],
                     ['cfggr_hwstride', gr, (width << 32)+1]])
        if tensor == 2:
            rows.extend([['dma_st', gr, tr], ['sync_i', 0xdeadbeef, 0]])
        else:
            rows.append(['dma_ld', tr, gr])

    def weight(j):
        ver = j % 2
        reg = 15 if ver else 10
        tensor(reg, addr['W1_v1' if ver else 'W1'], 64, 128)
        transfer(35 if ver else 33, reg, 1, j*16384, 64, 128)

    for i in range(2):
        tensor(8+i, i*256, 64, 128)
        transfer(32, 8+i, 0, i*16384, 64, 128)
    weight(0)
    for j in range(5):
        for i in range(2):
            tensor(11+i, 768+256*i, 64, 64, 2)
            rows.extend([['cfg_quant', 0], ['cfg_satu', 0, 0],
                         ['fmm2_nt', 11+i, 8+i, 15 if j % 2 else 10, 0, 0, 0]])
            if not i and j < 4:
                weight(j+1)
        for i in range(2):
            tensor(13+i, 1280+i*128, 64, 64)
            rows.extend([['cfg_satu', 0, 1], ['cfg_round_mode', 0], ['cvt_f2f', 13+i, 11+i]])
        tensor(31, 1280, 128, 64)
        transfer(34, 31, 2, j*128, 128, 64)
    return rows, args


class TestReadBack(unittest.TestCase):
    def test_positions(self):
        rows, args = fixture()
        es, positions = recover(rows, *args)
        validate_cut(positions, 2, 2, 1)
        self.assertEqual([e['dst'] for e in es if e['kind'] == 'weight'],
                         ['W1', 'W1_v1', 'W1', 'W1_v1', 'W1'])
        with self.assertRaises(ValueError):
            validate_cut(positions, 2, 2, None)

    def test_operand_drift(self):
        for name, reg, delta in [('cfgtr', 15, -256), ('cfggr', 33, 5*16384),
                                 ('cfggr_hwstride', 34, 1), ('fmm2_nt', 12, 5),
                                 ('cfg_satu', 0, 1), ('sync_i', 0xdeadbeef, 1)]:
            rows, args = fixture()
            field = next(t for t in rows if t[0] == name and t[1] == reg)
            field[3 if name == 'fmm2_nt' else 2] += delta
            with self.assertRaises(ValueError):
                recover(rows, *args)

    def test_repetition_and_ownership(self):
        rows, args = fixture()
        for changed in (rows[:-1], rows+rows[15:22], rows[:15]+rows[22:]):
            with self.assertRaises(ValueError):
                recover(changed, *args)
        with self.assertRaises(ValueError):
            recover(rows, 1, *args[1:])
        self.assertEqual(len(recover(rows, *args)[1]), 5)
