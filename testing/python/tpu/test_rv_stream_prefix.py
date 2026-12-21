# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Finite NT diagnostic domain. No runtime imports."""
import sys
import types
import unittest
from pathlib import Path

pkg = types.ModuleType("pure_prefix")
pkg.__path__ = [str(Path(__file__).resolve().parents[3] / "tilelang/engine")]
sys.modules[pkg.__name__] = pkg
from pure_prefix.rv_stream_nt import probe_domain, nt_grid


class PrefixTest(unittest.TestCase):
    def setUp(self):
        self.plan = dict(geometry=[64, 128, 512], D=2048, cores=1, path=dict(strict=True))

    def test_grid_order(self):
        for ranks in (1, 2, 4):
            for groups in (1, 2, 4):
                if ranks % groups:
                    with self.assertRaises(ValueError):
                        nt_grid(2048, (64, 128, 512), ranks, groups, 'row')
                    continue
                x = ranks // groups
                for walk in ('row', 'snake', 'column'):
                    grid = nt_grid(2048, (64, 128, 512), ranks, groups, walk)
                    self.assertEqual(len(grid), ranks)
                    for r, boxes in enumerate(grid):
                        expect = [(a, c) for a in range(0, 2048, 64) for c in range(0, 2048, 128)
                                  if a*groups//2048*x + c*x//2048 == r]
                        if walk == 'column':
                            expect.sort(key=lambda p: p[::-1])
                        elif walk == 'snake':
                            expect.sort(key=lambda p: (p[0], -p[1] if p[0]//64%2 else p[1]))
                        self.assertEqual([(a,c) for a,b,c,d in boxes], expect)
        for invalid in [(128, 96, 512), (64, 128, 320)]:
            with self.assertRaises(ValueError):
                nt_grid(2048, invalid, 4, 2, 'row')

    def test_sparse(self):
        for count in (4, 16, 64, 256):
            probe = probe_domain(self.plan, count, 4)
            ids = probe['tiles']
            self.assertEqual((ids[0], ids[-1], len(set(ids))), (0, 511, count))
            self.assertEqual(probe['k'], 2048)
        for n in (0, 1, 2, 4):
            self.assertEqual(probe_domain(self.plan, 1, n)['copy'], not n)

    def test_rejections(self):
        for args in [(0, 1), (1, True), (1, 3), (4, 2), (512, 4)]:
            with self.assertRaises(ValueError):
                probe_domain(self.plan, *args)
        with self.assertRaises(ValueError):
            probe_domain(dict(self.plan, cores=2), 1, 4)


if __name__ == "__main__":
    unittest.main()
