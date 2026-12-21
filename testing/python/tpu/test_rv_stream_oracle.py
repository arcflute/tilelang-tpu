# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Tiny exact scheduling checks with independent timing and precedence state."""

import sys
import types
import unittest
from functools import lru_cache
from pathlib import Path

pkg = types.ModuleType('rv_oracle')
pkg.__path__ = [str(Path(__file__).resolve().parents[3] / 'tilelang/engine')]
sys.modules[pkg.__name__] = pkg
from rv_oracle.rv_stream_fragments import graph
from rv_oracle.rv_stream_hierarchy import prepare
from rv_oracle.rv_stream_matrix import tile_graph
from rv_oracle.rv_stream_timeline import exact_orders, search, timeline


def reference(actions, dependencies, width, limit=250000):
    """Count ideals by bit set, but retain every cost path up to the leaf limit."""
    masks = [sum(1 << i for i in parents) for parents in dependencies]
    n = len(masks)
    if n > 28 or limit < 1 or len(actions) != n:
        raise ValueError('oracle domain')

    def eligible(done):
        return (i for i, mask in enumerate(masks)
                if not (1 << i & done) and done & mask == mask)

    @lru_cache(None)
    def ways(done):
        if done == (1 << n) - 1:
            return 1
        return sum(ways(done | (1 << i)) for i in eligible(done))

    count = ways(0)
    if count == 0:
        raise ValueError('cyclic or absent predecessor')
    best = None
    examined = 0

    def extend(done, path, clock, last_dma, free, ready):
        nonlocal examined, best
        if len(path) == n:
            bounds = [max(p) for p in free]
            value = sum(bounds) + max(bounds)
            best = min(best, (value, path)) if best is not None else (value, path)
            examined += 1
            return
        for node in eligible(done):
            if examined == limit:
                return
            kind, work, fields = actions[node]
            changed = last_dma is not None and kind != 1 and kind != last_dma
            issue = clock + width * (2 + int(changed) + fields)
            ports = [list(a) for a in free]
            ends = [list(a) for a in ready]
            for mode, state in enumerate(ports):
                port = 0 if mode and kind == 2 else kind
                release = max((ends[mode][j] for j in dependencies[node]), default=0)
                end = max(state[port], release, issue) + work
                state[port] = ends[mode][node] = end
            extend(done | (1 << node), path + (node,), issue,
                   last_dma if kind == 1 else kind, ports, ends)

    extend(0, (), 0, None, [[0]*3]*2, [[0]*n]*2)
    return count, examined, best


class Oracle(unittest.TestCase):
    def test_small_and_asymmetric(self):
        for tiles, pattern in ((1, 'U2A'), (2, 'U2B'), (4, 'U0'), (4, 'U2A')):
            h = prepare(tiles * 64, 512, 512, dict(
                version=3, cores=1, distribution='linear', rotate=False,
                method='critical', pattern=pattern, separate=False,
                strict=False, compact=True, layout='best', probe=False))
            nodes, deps, _ = graph(h['local'], 512, pattern, 2)
            work = [(i, int(j == 0), max(0, i % 4 - 1), amount) for i, j, amount in nodes]
            costs = [(k, [9, 6, 11][k] * size, fields) for _, fields, k, size in work]
            total, tested, (bound, path) = reference(costs, deps, 512, limit=1024)
            self.assertEqual(tested, min(total, 1024))
            self.assertEqual(len(list(exact_orders(deps, 1024))), tested)
            def score(p):
                self.assertEqual(sorted(p), list(range(len(deps))))
                for j, i in enumerate(p):
                    self.assertTrue(deps[i].issubset(p[:j]))
                z = [timeline(nodes, deps, p, 512, u)[0] for u in (True, False)]
                return sum(z) + max(z)
            self.assertEqual(bound, score(path))
            if tested == total:
                candidates = list(exact_orders(deps))
                self.assertEqual(min(map(score, candidates)), bound)
            for method in ('adaptive', 'critical', 'fifo', 'modulo'):
                p, info = search(h['local'], nodes, deps, 512, dict(method=method))
                self.assertEqual(info['cost'], score(p))
                if tested == total:
                    self.assertGreaterEqual(score(p), bound)

    def test_reduction(self):
        nodes = tile_graph('gemm', [0, 64, 0, 128], 1024, 512)
        edges = [{p for p, _ in node['edges']} for node in nodes]
        costs = [(k, t, 1) for k, t in [(0, 9), (0, 9), (1, 12)]*2 + [(1, 2), (2, 11)]]
        count, tested, (_, path) = reference(costs, edges, 1)
        self.assertEqual(count, tested)
        self.assertLess(path.index(2), path.index(5))
        other = [set(e) for e in edges]
        other[2].add(5)
        with self.assertRaises(ValueError):
            reference(costs, other, 1)


if __name__ == '__main__':
    unittest.main()
