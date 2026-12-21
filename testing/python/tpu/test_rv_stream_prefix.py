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
from pure_prefix.rv_stream_nt import probe_domain


class PrefixTest(unittest.TestCase):
    def setUp(self):
        self.plan = dict(geometry=[64, 128, 512], D=2048, cores=1, path=dict(strict=True))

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
