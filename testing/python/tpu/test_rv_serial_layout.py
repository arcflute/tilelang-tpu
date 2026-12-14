# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Structural tests for the fully drained, original-order comparison."""
import importlib
import unittest
from copy import deepcopy

from test_rv_order import pkg
from test_rv_descriptor_order import paired

L = importlib.import_module(pkg.__name__ + '.rv_order_layout_check')
M = importlib.import_module(pkg.__name__ + '.rv_mixed_preview')
O = importlib.import_module(pkg.__name__ + '.rv_mixed_completion')
F = importlib.import_module(pkg.__name__ + '.rv_order_values')
guard = L.MIXED_GUARD


class SourceOrder(unittest.TestCase):
    def test_packet_segments(self):
        source = guard+'void fn(){view;config;issue;drain;}'
        lengths = [5,7,6,6]
        offset = len('void fn(){')
        log = []
        for label, length in zip(('views','configure','issue','wait'), lengths):
            log.append(dict(kind='order_segment', rank='0', part=label,
                            begin=str(offset), end=str(offset+length)))
            offset += length
        self.assertEqual(L._packets(source,log,'fn'),
                         (guard+'void fn(){',{0:['view;','config;','issue;','drain;']},'}'))
        for key, value in [('rank','2'),('part','issue'),('begin','1'),('end','900')]:
            bad = deepcopy(log)
            bad[1][key] = value
            with self.assertRaises(ValueError):
                L._packets(source,bad,'fn')

    def test_no_serial_budget(self):
        for replays, limited in ((4,False),(3,True)):
            out = M._layout(None, {}, dict(replays=replays,study=dict(limited=limited)),{}, {})
            self.assertEqual(out['status'],'BOUNDED')
            self.assertFalse(any(out['charges'].values()))
            self.assertNotIn('result',out)

    def test_full_prefix_from_source(self):
        c = paired()
        order = list(range(len(c['issued'])))
        c.update(groups=[[i] for i in order], prefixes=[order[:i+1] for i in order], credits=1)
        for op in c['issued']:
            if op['kind']=='load':
                old = next(key for key in op['fields'] if key.startswith('TR'))
                op['fields']['TR9'] = op['fields'].pop(old)
                op['fields']['TR9'][0] = '9'
        a = O.gated(c, [], 'read')
        self.assertEqual(a['status'], 'VALID_UNDER_CONTRACT')
        self.assertEqual(a['completion_orders'],1)
        c['prefixes'][2].pop(0)
        self.assertEqual(O.gated(c, [], 'read')['status'],'INVALID')

    def test_operand_route(self):
        # Equal data cannot justify a different producer, slot or use direction.
        accesses = [dict(operand=j,mode=mode,space='LMEM',region=[[0,4],[0,32]],
                         instance=str(j),owner=j,shape=[4,32],dtype='float16')
                    for j, mode in enumerate((2,1,1))]
        op = dict(operation='tl.tpu.add', accesses=accesses)
        self.assertEqual(F._access(op,[64,0,128]), ('add',['L0','L128'],'L64'))
        accesses[1]['owner'] = 2
        self.assertNotEqual(F._access(op,[64,0,128])[1],['L0','L128'])
        accesses[2]['mode'] = 2
        with self.assertRaises(ValueError):
            F._access(op,[64,0,128])
