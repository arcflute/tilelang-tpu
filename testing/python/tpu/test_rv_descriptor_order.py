# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Single-credit order comparisons and the legacy contract boundary."""
from copy import deepcopy
import importlib
import unittest

from test_rv_order import paired, O, Q, pkg

D = importlib.import_module(pkg.__name__ + '.rv_order_delta')
J = importlib.import_module(pkg.__name__ + '.rv_execution_check')


def fixture():
    old = paired()
    old['shape'] = [4,32]
    order = [i for group in old['groups'] for i in group]
    original = old['issued'][1]
    original.update(generation=3, bindings=['right', 'slot'],
                    descriptors=[{'native_address': 64}])
    new = deepcopy(old)
    new.update(groups=[[i] for i in order], credits=1,
               prefixes=[order[:k+1] for k in range(len(order))])
    return old, new


def request():
    return dict(scenario='P0', credits=2, class_limits=dict(tensor_dma=1, tensor_arithmetic=1),
                prefix_study='rv-mixed-prefix-v1', load_reference='rv-load-reference-v1',
                role_study=dict(roles='inputs_and_output', version='synthetic-role-placement-v1',
                                attempts=100, replays=1),
                descriptor_pool=paired()['descriptor_pool'],
                order_study=dict(version=Q.DESCRIPTOR_VERSION, domain='synthetic_test',
                                 route='descriptor', assumptions=dict.fromkeys(Q.SERIAL_GUARDS, True)))


class SerialDescriptor(unittest.TestCase):
    def test_guards(self):
        req = request()
        Q.validate(req)
        self.assertNotIn('issue_preserves_prepared', req['order_study']['assumptions'])
        for key in Q.SERIAL_GUARDS:
            for value in (1, False, None):
                changed = deepcopy(req)
                changed['order_study']['assumptions'][key] = value
                with self.assertRaises(ValueError):
                    Q.validate(changed)
        for key, value in [('version', Q.VERSION), ('route','first'), ('route','compare'),
                           ('domain','real'), ('execution_allowed', True)]:
            changed = deepcopy(req)
            changed['order_study'][key] = value
            with self.assertRaises(ValueError):
                Q.validate(changed)

    def test_descriptor_pool(self):
        for changed in (dict(occupied=[17]), dict(reserved=[17]), dict(excluded=[17]),
                        dict(registers=[]), dict(registers=[True]), dict(registers=[32]),
                        dict(registers=[9]), dict(registers=['11'])):
            cfg = request()
            cfg['descriptor_pool'].update(changed)
            with self.assertRaises(ValueError):
                Q.validate(cfg)

    def test_serial_reuses_no_preparation(self):
        old, new = fixture()
        frozen = deepcopy((old,new))
        stage = O.serial_descriptor(new, old)
        self.assertEqual(stage['status'], O.VALID)
        self.assertEqual(stage['completion_orders'], 1)
        ref = J.reference(new, [], 'read', stage['witnesses'])
        self.assertEqual(ref, {k:stage[k] for k in ref})
        self.assertEqual(frozen,(old,new))
        self.assertEqual(O.gated(new, [], 'read')['status'], 'INVALID')

    def test_assignment_cannot_drift(self):
        for key, value in [('bindings',['slot','right']), ('generation',False),
                           ('descriptors',[{'native_address':128}]), ('fields',{})]:
            old, new = fixture()
            new['issued'][1][key] = value
            self.assertEqual(O.serial_descriptor(new,old)['status'], 'INVALID', key)

    def test_serial_prefix_and_ownership(self):
        for fault in ('tr','pool','hidden','shape','marker','pending','leak','slot','credit','rank'):
            old, new = fixture()
            if fault == 'tr':
                new['issued'][4]['fields']['TR17'] = ['9']
            elif fault == 'pool':
                old['descriptor_pool']['occupied'] = [17]
            elif fault == 'hidden':
                new['issued'][2]['fields']['TR17'] = ['17']
            elif fault == 'shape':
                new['shape'] = [8,16]
            elif fault == 'marker':
                new['prefixes'][2].pop()
            elif fault == 'pending':
                new['groups'][2:4] = [[4,2]]
            elif fault == 'leak':
                new['groups'].pop()
            elif fault == 'slot':
                new['issued'][4]['dest'] = new['issued'][1]['dest']
            elif fault == 'credit':
                new['credits'] = True
            else:
                new['groups'][2:4] = [[2],[4]]
            self.assertEqual(O.serial_descriptor(new, old)['status'], 'INVALID', fault)

    def test_marker_grammar(self):
        before = D.MIXED_GUARD + '  rvt_dma_ld(17, 32);\n'
        single = '  __tilelang_shadow_wait(2);\n'
        tagged = '  __tilelang_shadow_wait(2, 0xdeadbeef, 0);\n'
        self.assertEqual(D._project(before+single,[3],role=True),
                         D._project(before+tagged,[3]))
        for text,role in ((single, False), (tagged, True), ('', True), (single*2, True),
                          (tagged.replace('deadbeef','0'),False), (tagged.replace('(2','(3'),False)):
            with self.assertRaises(ValueError):
                D._project(before+text, [3], role=role)
