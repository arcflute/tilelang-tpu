# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Standard library checks of a single preconfigured pair and its controls."""
import importlib
import unittest
from copy import deepcopy

from test_rv_staged import O, sample, pkg
from test_rv_descriptors import pool
from test_rv_load_records import R, V, event, reference, specimen

Q = importlib.import_module(pkg.__name__+'.rv_order_check')
F = importlib.import_module(pkg.__name__+'.rv_order_values')
J = importlib.import_module(pkg.__name__+'.rv_execution_check')


def paired():
    c = sample()
    c.update(profile='P0', limits=dict(dma=1,arithmetic=1), descriptor_pool=pool(17),
             groups=[[0],[1],[4,2],[3],[5],[6],[7]])
    c['prefixes'] = [sum(c['groups'][:j+1],[]) for j in range(len(c['groups']))]
    new = deepcopy(c['source'])
    for j,t in enumerate(new):
        t['name'] = str(j+len(new))
        if t['kind']=='load':
            t['reads'][0] += '_next'
        if t['kind']=='store':
            t['dest'] += '_next'
    c['source'].extend(new)
    c['issued'].extend(deepcopy(new))
    next_load = c['issued'][4]
    next_load['dest'] = 'L3'
    next_load['fields'].pop('TR9')
    next_load['fields']['TR17'] = ['17']
    c['issued'][6]['reads'][0] = 'L3'
    return c


class Preconfigured(unittest.TestCase):
    def test_projection(self):
        programs = paired()['issued']
        first,second = programs[4],programs[2]
        slots = dict(L0='0',L1='1')
        ok = F.interleave(first,second,slots,['0','1'])
        self.assertEqual(ok,dict(orders=20,first_error=None))
        first['dest'] = 'L0'
        bad = F.interleave(first,second,slots,['0','1'])
        self.assertEqual(bad['orders'],20)
        self.assertEqual(bad['first_error'],dict(prefix=['load_read','load_write','lhs'],
                         slot='L0',expected='0',actual='4',operand=0))

    def test_numeric_projection(self):
        # An FP16 tie rounds before a second addition. Tags are checked separately.
        x = F._apply('add',[(1.0,),(2**-11,)])
        self.assertEqual(x,(1.,))
        self.assertEqual(F._apply('add',[x,(-1.,)]),(0.,))
        self.assertNotEqual(F._input('A',2),F._input('B',2))

    def test_complete_and_gated(self):
        c = paired()
        original = deepcopy(c)
        for gate,edges in [('read',[]),('read',[[4,2]]),('publish',[[4,2]])]:
            record = O.gated(c,edges,gate,prepare=True)
            self.assertEqual(record['status'],O.VALID)
            self.assertEqual(record['completion_orders'],1 if edges else 2)
            self.assertEqual(record['distinct_outputs'],1)
            p = J.reference(c,edges,gate,record['witnesses'],prepare=True)
            self.assertEqual({k:record[k] for k in p},p)
            if edges:
                reads = {w['action'][0]:w['blocked'] for w in record['witnesses']
                         if w['action'][0].startswith('read')}
                self.assertEqual(reads,dict.fromkeys(('read0','read1'),gate=='read'))
        self.assertEqual(c,original)

    def test_phase_conflicts(self):
        for fault in ('alias','swap','missing','pool','release','credit','repeat','round'):
            c = paired()
            ops = c['issued']
            if fault=='alias':
                ops[4]['dest']='L0'
            elif fault=='swap':
                ops[2]['reads'].reverse()
            elif fault=='missing':
                del ops[4]['fields']['GR32']
            elif fault=='pool':
                c['descriptor_pool']['occupied']=[17]
            elif fault=='release':
                c['prefixes'].pop()
            elif fault=='credit':
                c['credits']=1
            elif fault=='repeat':
                c['groups'][2][1]=4
            else:
                ops[2]['fields']['CFG:round_mode']=['1']
            r = O.gated(c,[],'read',prepare=True)
            self.assertEqual(r['status'],'INVALID',fault)

    def test_bound(self):
        self.assertEqual(O.gated(paired(),[],'read',prepare=True,max_states=10)['status'],
                         'BOUNDED')
        self.assertEqual(O.gated(paired(),[],'read',prepare=True,max_states=100001)['status'],
                         'INVALID')

    def test_reference(self):
        issue = '    rvt_dma_ld(9, 32);\n'
        wait = 'rvt_sync_i(0xdeadbeef, 0);\n'
        head = '  for (int32_t k = 0; k < 3; ++k) {\n'
        end = '  }\n  '+wait
        plain = head+issue+end
        guarded = Q.REF_GUARD+head+issue+'    '+wait+end
        e = [dict(kind='operation',operation='tl.tpu.copy',emitted_c=issue+'    '+wait)]
        p = dict(tasks=[dict(operation='tl.tpu.copy')]*3)
        self.assertEqual(Q.reference(plain,dict(source=guarded,events=e),p),3)
        for text in (guarded.replace('deadbeef','bad'),guarded.replace(', 0);',', 1);'),
                     guarded.replace('k < 3','k < 2'),guarded.replace('ld(9','ld(8'),
                     Q.REF_GUARD+plain,guarded+wait,guarded.replace('    '+wait,'  '+wait)):
            with self.assertRaises((ValueError,StopIteration)):
                Q.reference(plain,dict(source=text,events=e),p)

    def test_evidence_labels_are_not_authority(self):
        view = reference()
        for key in ('tag','storer','epoch','real','visible'):
            record = specimen(view)
            if key=='real':
                record['domain']='real'
            elif key=='visible':
                del event(record,'wait_return')['fields']['device_visible']
            else:
                op = dict(tag='snapshot',storer='store',epoch='publish')[key]
                event(record,op)['fields'][key] = 'other' if key=='storer' else 42
            got = R.read(view,record)
            self.assertIs(got['execution_allowed'],False)
            if key=='real':
                self.assertEqual(got['status'],'INVALID')
                continue
            self.assertEqual(V.verify(view,record,got),'MATCHED')
            chain = got['chains'][1]
            self.assertEqual(chain['status'],'UNKNOWN' if key=='epoch'
                             else 'MATCHED_UNDER_CONTRACT')
            if key=='visible':
                self.assertEqual(chain['rights']['device_visible'],'UNKNOWN')
