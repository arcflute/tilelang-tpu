# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Offline receipt and purpose checks with synthetic inputs only."""
from copy import deepcopy
import importlib
import unittest

from rv_portable_audit import check_sites, check_tree
from test_rv_descriptor_order import request
from test_rv_order import pool, pkg

reader = importlib.import_module(pkg.__name__ + '.rv_late_model_check')


def sample():
    created = [dict(label=str(i), identity='initial-' + str(i),
                    private=[i] if i else [], parent=str(i-1) if i else None)
               for i in range(3)]
    seen = {r['label']: r['identity'] for r in created}
    witness = dict(created=created, observed=seen, exited=list(seen.values()), samples=[list(seen)])
    tree = dict(return_code=0, tree_empty=True, affinity_width=2, exited=list(seen),
                pids=[dict(deepcopy(p), pidfd=True, main=i == 0) for i, p in enumerate(created)],
                samples=[dict(memory=1024, tasks=3, shmem=0, masks=[[0, 1]], pids=list(seen))])
    return witness, tree


class LateTest(unittest.TestCase):
    def test_strict_status_and_limits(self):
        witness, tree = sample()
        check_tree(tree, witness)
        for key in ('memory', 'tasks', 'shmem', 'return_code'):
            for value in (False, -1):
                t = deepcopy(tree)
                (t if key == 'return_code' else t['samples'][0])[key] = value
                with self.assertRaises(ValueError):
                    check_tree(t, witness)
        check_tree(tree, witness)

    def test_independent_creation(self):
        witness, tree = sample()
        for key in ('alias', 'init', 'pidfd', 'identity'):
            t = deepcopy(tree)
            if key == 'alias':
                t['pids'][2]['label'] = '0'
                t['exited'][2] = '0'
            elif key == 'init':
                for v in (t['pids'], t['exited'], t['samples'][0]['pids']):
                    v.pop(1)
            elif key == 'pidfd':
                t['pids'][1]['pidfd'] = False
            else:
                t['pids'][2]['identity'] = 'reused'
            with self.assertRaises(ValueError):
                check_tree(t, witness)

    def test_link_bijection(self):
        doc = dict(object='a', funcs={}, code={})
        linked = dict(object='a', entries={}, sites=[])
        for i, name in enumerate(('example', 'main_kernel', 'main_kernel_wrapper')):
            pc = 16*i
            doc['funcs'][name] = [pc, 5]
            doc['code'][name] = [[pc, 5, 'jmp' if i == 2 else 'call', '', name]]
            linked['entries'][name] = dict(base=100+pc, length=5, origin=pc)
            linked['sites'].append(dict(obj=pc, linked=100+pc, target=name, plt=200+pc, got=300+pc))
        self.assertEqual(check_sites(doc, linked), [0, 16, 32])
        for key in ('object', 'repeat', 'target', 'gap'):
            bad = deepcopy(linked)
            if key == 'object':
                bad['object'] = 'other'
            elif key == 'repeat':
                bad['sites'][1] = bad['sites'][0]
            elif key == 'target':
                bad['sites'][1]['target'] = 'example'
            else:
                bad['entries']['example']['length'] += 1
            with self.assertRaises(ValueError):
                check_sites(doc, bad)

    def test_narrow_request(self):
        cfg = request()
        cfg['descriptor_pool'] = pool(11)
        cfg['late_model_study'] = dict(version=reader.VERSION, purpose='MODEL_TEST_SOURCE',
                                       target='cmodel', domain='synthetic_test',
                                       late_writes_preserve_dma=True, no_async_config_writers=True,
                                       numeric_state_disjoint=True)
        reader.validate_request(cfg)
        for key, value in [('target', 'board'), ('parallel', False), ('domain', 'real'),
                           ('late_writes_preserve_dma', 1), ('direction', 'reverse'),
                           ('numeric_state_disjoint', None), ('no_async_config_writers', False)]:
            bad = deepcopy(cfg)
            bad['late_model_study'][key] = value
            with self.assertRaises(ValueError):
                reader.validate_request(bad)
        for number in (9, 17):
            with self.assertRaises(ValueError):
                reader.validate_request(dict(cfg, descriptor_pool=pool(number)))
        reader.validate_request(cfg)
