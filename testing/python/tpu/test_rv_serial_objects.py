# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Static object syntax and independent call-span binding."""
from copy import deepcopy
import importlib
import unittest

from test_rv_descriptor_order import request, Q
from test_rv_order import pkg

check = importlib.import_module(pkg.__name__+'.rv_serial_objects_check')
producer = importlib.import_module(pkg.__name__+'.rv_serial_objects')


def static_request():
    req = request()
    req.update(layout_study='rv-serial-layout-v1',
               order_study=dict(version=Q.ET_REL_VERSION, route='serial', domain='synthetic_test',
                                target='cmodel', format='ET_REL'))
    return req


class StaticRequest(unittest.TestCase):
    def test_model_only(self):
        cfg = static_request()
        Q.validate(cfg)
        for key, val in (('target','pcie'),('format','shared'),('route','compare'),
                         ('domain','actual'),('verified',True),('version',Q.DESCRIPTOR_VERSION)):
            bad = deepcopy(cfg)
            bad['order_study'][key] = val
            with self.assertRaises(ValueError):
                Q.validate(bad)

    def test_no_control_or_partial_layout(self):
        for change in (dict(layout_study=None), dict(snapshot_study={}), dict(scope_text=False),
                       dict(credits=True), dict(scenario='P1')):
            with self.assertRaises(ValueError):
                Q.validate(dict(static_request(), **change))
        bad = static_request()
        bad['role_study']['roles'] = 'inputs'
        with self.assertRaises(ValueError):
            Q.validate(bad)

    def test_rank_changes_without_changing_the_call(self):
        events = []
        for i in range(12):
            events.extend([dict(kind='configure'), dict(kind='issue', node_index=str(i), source_ordinal=str(i),
                                    task='task'+str(i)), dict(kind='wait', event_id=str(3*i+2))])
        before = deepcopy(events)
        order = [0,10,1] + list(range(2,10)) + [11]
        out = producer._events(dict(events=events), [dict(source=str(i)) for i in order])
        self.assertEqual(events, before)
        for rank, n in enumerate(order):
            configure, send, drain = out[3*rank:3*rank+3]
            self.assertEqual(configure['task'], 'task'+str(n))
            self.assertEqual(send['node_index'], str(rank))
            self.assertEqual([int(s) for s in drain['covers'].split(',')], sorted(order[:rank+1]))

    def test_unsupported_size_and_bounded(self):
        # No TVM required for the rejection envelope at the final consumer.
        from unittest.mock import patch
        preview = importlib.import_module(pkg.__name__+'.rv_mixed_preview')
        for tag in ('BOUNDED', 'UNSUPPORTED', 'INVALID', 'other'):
            with patch.object(producer, 'describe_pair',
                              return_value=dict(status=tag, pair={'forged':True}, reason='budget')):
                got = preview._static_pair(None, None, [], ())
            self.assertEqual(got['status'], tag if tag != 'other' else 'INVALID')
            self.assertNotIn('pair', got)
            self.assertIs(got['SAFE_TO_RUN'], False)
            self.assertIs(got['execution_allowed'], False)
