# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Run without a process, compiler, allocation or device."""
from copy import deepcopy
import struct
import unittest

from rv_host_audit import check_block, check_inputs, check_trace, compare, fingerprint


class ParentEvidence(unittest.TestCase):
    def test_missing_references_even_when_both_maps_agree(self):
        data = {x: bytes([i])*8 for i, x in enumerate('A B RNE RTZ RUP RDN'.split())}
        for values in (data, {}, {k:data[k] for k in 'AB'}):
            pins = {k:fingerprint(v) for k,v in values.items()}
            if values == data:
                check_inputs(values, pins, 8)
            else:
                with self.assertRaises(ValueError):
                    check_inputs(values, pins, 8)

    def test_correlated_changes_and_status_types(self):
        names = ['init','open','send','finish']
        types = dict(init=[], open=['str'], send=['ptr','size'], finish=['ptr'])
        trace = [dict(index=i, name=n, types=types[n], **{'return': int(i == 1)})
                 for i,n in enumerate(names)]
        check_trace(trace, names, types, 'open')
        for index, key, val in [(0,'name','send'),(2,'types',['size','ptr']),
                                (1,'return',True),(1,'return',0),(3,'return',False),
                                (3,'return',1),(0,'index',False)]:
            changed = deepcopy(trace)
            changed[index][key] = val
            with self.assertRaises(ValueError):
                check_trace(changed, names, types, 'open')

    def test_guarded_offsets(self):
        for bases in ([128,896,1664], [128,768,1664], [128,897,1664]):
            block = struct.pack('<QQQ', *(x+128 for x in bases))
            if bases[1] == 896:
                check_block(bases, block, 128, 512)
                with self.assertRaises(ValueError):
                    check_block(bases, block[::-1], 128, 512)
            else:
                with self.assertRaises(ValueError):
                    check_block(bases, block, 128, 512)

    def test_blind_tile_counts_after_transport(self):
        refs = {s:b'xx'*8 for s in ('RNE','RTZ','RUP','RDN')}
        sent = [bytes([x])+b'00'*8+bytes([x+3]) for x in range(3)]
        out = sent[2][:1]+b'xx'*2+b'yy'+b'xx'*5+sent[2][-1:]
        frames = [s.hex() for s in sent[:2]+[out]]
        reply = dict(token='test', ok=True, clean=True, copies=frames, **{'return':0})
        r = compare(reply,'test',sent,refs,1,4)['comparisons']['RNE']
        self.assertEqual((r['tile'],r['first']['column']), ([0,1],2))
        for change in (dict(clean=False), dict(token='old'), dict(copies=frames[:-1]),
                       dict(copies=frames[:2]+[out.hex()+' ']),
                       dict(copies=frames[:2]+[sent[2].hex()])):
            with self.assertRaises(ValueError):
                compare(dict(reply,**change),'test',sent,refs,1,4)


    def test_error_precedes_a_missing_suffix(self):
        names = ['open', 'done']
        types = {'open': [], 'done': []}
        head = dict(index=0, name='open', types=[], **{'return':0})
        with self.assertRaisesRegex(ValueError, 'at 0 open'):
            check_trace([head], names, types, 'open')
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            check_trace([dict(head, **{'return': 1})], names, types, 'open')
