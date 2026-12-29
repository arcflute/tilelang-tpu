# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
import unittest
from importlib import import_module
from test_rv_plan_verify import pkg

module = import_module(pkg.__name__ + '.rv_stream_probe')


def plan():
    addr = {'X'+str(i): i*16384 for i in range(4)}
    addr.update(W0=65536, W1=114688, out=90112)
    # Keep the accumulator and reduction intervals disjoint.
    for i in range(4):
        addr['acc%d_0' % i] = 98304+i*4096
    return dict(execution_allowed=False, cores=4, cluster=[4, 1],
                output_leases=dict(merge=4), tile=[256, 256, 2048],
                addresses=addr, problem=dict(capacity=131072), shape=[2048]*3)


class Observability(unittest.TestCase):
    def test_chains(self):
        for n in (1, 2, 4, 8):
            graph = module.probe(plan(), 'matrix', n)
            ops = [e['op'] for e in graph['events']]
            self.assertEqual((ops.count('nt'), ops.count('acc')), (4, 4*(n-1)))
            self.assertEqual((ops.count('write'), ops.count('wait')), (1, 1))
            self.assertFalse(graph['execution_allowed'])

    def test_equivalent_work(self):
        cases = [module.probe(plan(), 'joint', 1, mode)['events']
                 for mode in ['sequential', 'reverse', 'inside', 'split']]
        self.assertEqual(len(set(map(str, cases))), 4)
        for case in cases:
            self.assertCountEqual(case, cases[0])

    def test_interval(self):
        for key in ('out', 'acc3_0', 'W1'):
            invalid = plan()
            invalid['addresses'][key] = 64
            with self.assertRaises(ValueError):
                module.probe(invalid, 'matrix', 1)

    def test_limit(self):
        for bad in (True, 0, 3, 9):
            with self.assertRaises(ValueError):
                module.probe(plan(), 'copy', bad)
