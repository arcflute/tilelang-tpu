# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
from importlib import import_module
import unittest

from test_rv_plan_verify import pkg

est = import_module(pkg.__name__+'.rv_panel_estimate')
typed = import_module(pkg.__name__+'.rv_stream_panel_typed')


class Checks(unittest.TestCase):
    def test_service_and_capacity(self):
        plan, _ = typed.lower_panels('bias_silu', 'trial', (512, 512, 512),
                                    (128, 128, 512), 2, 2,
                                    cluster=(2, 1), merge=2, wave=1)
        rates = {k: 1 for k in ('fixed', 'field', 'issue', 'switch', 'launch',
                                 'byte', 'nt', 'vector', 'sync')}
        paths = []
        for r in range(2):
            work = list(est.project(plan, r))
            stores = [n for n in work if n['engine'] == 'store']
            self.assertEqual(len(stores), 4)
            self.assertTrue(all(len(s['deps']) == 2 and s['rows'] == 256 for s in stores))
            paths.append(dict(writes=1000, nt=8, store=4,
                              bytes=sum(n['work'] for n in work
                                        if n['engine'] in ('load', 'store'))))
        for shared in (False, True):
            a = est.envelope(plan, paths, rates, shared=shared, drain=True)
            b = est.envelope(plan, paths, {k: v*12 for k, v in rates.items()},
                             shared=shared, drain=True)
            self.assertEqual(b['cost'], 12*a['cost'])
            self.assertEqual(a['imbalance'], 0)
        for k in ('nt', 'store', 'bytes'):
            with self.assertRaises(ValueError):
                est.envelope(plan, [paths[0], dict(paths[1], **{k: 0})], rates)

    def test_no_leakage(self):
        path = [dict(bytes=1024, writes=32)]
        old = [('a', path, (6, 2, 9))]
        for mode in ('count', 'coarse', 'bottleneck'):
            self.assertEqual(est.calibrated(old, ('b', path), mode), (6, 2, 9))
            for train, key in ((old, 'a'), (old+old, 'b'), ([], 'b')):
                with self.assertRaises(ValueError):
                    est.calibrated(train, (key, path), mode)
