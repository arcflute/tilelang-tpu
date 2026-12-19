# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Pure synthetic regression tests. Neither a builder nor a dispatcher is imported."""
import importlib.util
from pathlib import Path
import unittest

source = Path(__file__).resolve().parents[3] / 'tilelang/engine/rv_stream_plan.py'
spec = importlib.util.spec_from_file_location('rv_stream_plan', source)
plan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan)


class Scheduling(unittest.TestCase):
    def test_open_buffer_domain(self):
        x = plan.schedule(4, 4, True)
        self.assertEqual(x['versions'], [2, 2, 2])
        self.assertEqual(len(x['groups']), 6)
        self.assertEqual(max(map(len, x['groups'])), 4)
        self.assertEqual(len(x['proposals']), 81)
        plan.verify(x)

    def test_windows_and_tail(self):
        for n in (3, 4, 5, 7, 11, 128):
            for w in (min(n, 4), n):
                for expanded in (False, True):
                    x = plan.schedule(n, w, expanded, 'ABWC')
                    plan.verify(x)
                    if n == 128 and expanded:
                        self.assertEqual(len(x['groups']), 130 if w == n else 192)

    def test_asymmetric(self):
        for v in ((1, 3, 2), (2, 2, 1), (3, 3, 3)):
            x = plan.schedule(18, 8, True, versions=v, depth=3)
            edges, _ = plan.verify(x)
            self.assertEqual(len([e for e in edges if e[2] == 'RAW']), 54)

    def test_reject(self):
        for v in ((0, 1, 1), (3, 2, 4)):
            with self.assertRaises(ValueError):
                plan.schedule(8, 8, True, versions=v)
        for i in range(3):
            p = plan.schedule(4, 4, True)
            if i == 0:
                p['groups'].pop()
            elif i == 1:
                p['groups'][0].append(2)
            else:
                p['versions'][0] = 1
            with self.assertRaises(ValueError):
                plan.verify(p)

    def test_barriers_cover_a_whole_wave(self):
        p = plan.schedule(128, 16, True)
        fences = plan.barriers(p, 'local')
        epoch = set()
        for i, wave in enumerate(p['groups']):
            for t in wave:
                if t%4 != 3:
                    dest = (t%4, (t//4%16) % p['versions'][t%4])
                    self.assertNotIn(dest, epoch)
                    epoch.add(dest)
            if i in fences:
                epoch.clear()
        self.assertFalse(epoch)
        self.assertEqual(len(plan.barriers(p, 'window')), 8)
        self.assertEqual(plan.barriers(p, 'exit'), set())
        self.assertEqual(len(plan.barriers(p, 'wave')), len(p['groups']))

    def test_coverage(self):
        for w in (512, 1024, 2048):
            starts = plan.offsets(2048, 2048, w)
            for j, a in enumerate(starts):
                r, c = divmod(j, 2048//w)
                self.assertEqual(a, (r*64*2048 + c*w)*2)
        with self.assertRaises(ValueError):
            plan.offsets(2048, 2048, 768)

    def test_bounded_policy_and_coverage(self):
        for count, window, expand in [(257, 4, True), (4, True, True), (4, 3, 1)]:
            with self.assertRaises(ValueError):
                plan.schedule(count, window, expand)
        for w in (512, 1024, 2048, 4096, 8192, 16384):
            spans = plan.offsets((1 << 22)//w, w, w)
            self.assertEqual(spans, list(range(0, 1 << 23, 128*w)))

    def test_wide_placement(self):
        p = plan.schedule(4, 4, True)
        buffers = [dict(name=role+str(i), size=32768) for role in 'ABC' for i in range(2)]
        problem = dict(bank_count=16, bank_size=16384, capacity=262144, buffers=buffers)
        for colour in range(8):
            starts = sorted(plan.place(problem, p['groups'], p['versions'], 4, colour).values())
            self.assertEqual(len(starts), 6)
            self.assertTrue(all(y-x >= 32768 for x,y in zip(starts, starts[1:] + [262144])))
        problem['capacity'] = 65536
        with self.assertRaises(ValueError):
            plan.place(problem, p['groups'], p['versions'], 4, 0)


class Feedback(unittest.TestCase):
    def test_matched_cohorts(self):
        spec = importlib.util.spec_from_file_location('feedback', source.with_name('rv_stream_feedback.py'))
        feedback = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(feedback)
        manifest = {k: dict(op="add", variant=k, entry=k, sha256=k*64, width=512, cols=2048)
                    for k in 'PG'}
        blocks = [[dict(label=k, session=k+str(i), elapsed_ns=duration, phase='score',
                        block=i+1, request_id=f'{k}-{i}', clock_ns=[5, 6, 5+duration, 1],
                        variant=k, module_sha256=k*64, entry=k, tile_w=512, view=2048,
                        clock='fixture', bdf='alias', runtime_sha256='runtime', host_sha256='host',
                        op='add', experiment='fixture', domain='fixture', ab_sha256='ab',
                        ref_sha256='ref', cores='1') for k, duration in zip('PG', pair)]
                  for i, pair in enumerate([(2, 5), (9, 4), (8, 6)])]
        self.assertEqual(feedback.rank(manifest, blocks, width=512), [(5,'G'), (8,'P')])
        for key, val in [('bdf','another'), ('module_sha256','G'*64), ('session','G1'),
                         ('block', 2), ('request_id', 'G-1'), ('clock_ns', [5,6,9,1]),
                         ('elapsed_ns', 3), ('elapsed_ns', True), ('phase','warmup'), ('op','mul')]:
            bad = [[row.copy() for row in block] for block in blocks]
            bad[0][0][key] = val
            with self.assertRaises(ValueError):
                feedback.rank(manifest, bad)


if __name__ == '__main__':
    unittest.main()
