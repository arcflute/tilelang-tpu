# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
import unittest
from importlib import import_module

from test_rv_plan_verify import pkg

panels = import_module(pkg.__name__ + '.rv_stream_panels')
scale = import_module(pkg.__name__ + '.rv_stream_scaling')


class Scaling(unittest.TestCase):
    def test_linear_view(self):
        import copy
        for r in (1, 2, 4):
            d = scale.scaling_domain(256*r, 4096, 4096, r, "weak")
            self.assertEqual([4]*r, list(map(len, d["domain"]["tiles"])))
            self.assertEqual(d["last_exclusive"], 2*512*r*2048)
            p = dict(cores=r, distribution="linear", rotate=False)
            regions = dict(policy=p, ownership=d["domain"])
            q = dict(rows=256*r, cols=4096, width=4096, regions=copy.deepcopy(regions),
                     starts=d["starts"], scaling=d)
            self.assertEqual(scale.check_scaling(q), d["starts"])
            q["regions"]["ownership"]["bytes"][0][0] += 128
            with self.assertRaises(ValueError):
                scale.check_scaling(q)
        self.assertEqual(scale.scaling_domain(1024, 4096, 4096, 4, "weak")["domain"],
                         scale.scaling_domain(1024, 4096, 4096, 4, "strong")["domain"])
        for r in (0, True, 3, 8):
            with self.assertRaises(ValueError):
                scale.scaling_domain(256, 4096, 4096, r, "weak")

    def test_merging(self):
        rates = dict(issue=8, turn=4, fence=3, matrix=1, vector=3, load=4, store=4)
        p = panels.panel_graph('gemm', (1024, 512, 2048), (128, 256, 2048),
                               2, 2, cluster=(4, 1), keep='X', defer=True)
        for n in (1, 2, 4):
            p['output_leases'] = panels.output_leases(p, n, n)
            a = scale.estimate(p, 0, rates)
            self.assertEqual(a['barriers'], 8 // n)
            self.assertEqual(a['logical'], panels.traffic(p, 0)['logical_bytes'])
            b = scale.scenarios(p, rates)
            for r in [4, 12]:
                self.assertEqual(tuple(x*r for x in b),
                                 scale.scenarios(p, {k: v*r for k, v in rates.items()}))

    def test_composable_costs(self):
        rates = dict(issue=2, turn=3, fence=2, matrix=1, vector=2, load=2, store=2)
        for op, mode in [('bias_silu', None), ('w8a16', 'vector'), ('w8a16', 'strips')]:
            p = panels.panel_graph(op, (512, 512, 512), (128, 256, 512),
                                   2, 2, cluster=(2, 1), keep='X', assembly=mode)
            self.assertTrue(all(v > 0 for v in scale.scenarios(p, rates)))
            self.assertEqual(scale.estimate(p, 1, rates)['logical'],
                             panels.traffic(p, 1)['logical_bytes'])

    def test_holdout(self):
        docs = {k: dict(per_rank=[dict(bytes=b)], digest=k)
                for k, b in zip('abcd', (2, 8, 3, 7))}
        samples = dict(a=[35, 5, 40], b=[72, 8, 80])
        scores = scale.predict(samples, docs)
        self.assertLess(scores['c'][-1], scores['d'][-1])
        self.assertEqual(set(scores), set('cd'))
        self.assertEqual(scale.shortlist(dict(a=100, b=100.1, c=100.2),
                                         dict(a=1, b=1, c=2)), ['a', 'c'])
        docs['c'] = docs['a']
        with self.assertRaises(ValueError):
            scale.predict(samples, docs)
