# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Synthetic panel events. No native calls."""
from copy import deepcopy
import importlib
import unittest

from test_rv_mixed import pkg

panels = importlib.import_module(pkg.__name__ + '.rv_binary_panels')


class PanelEvents(unittest.TestCase):
    def setUp(self):
        names = ['t' + str(i) for i in range(16)]
        self.program = dict(tasks=[dict(name=name) for name in names])
        self.plan = dict(compiler_only=True, applied_to_IR=False, events=[],
                         load_tr={names[i]: 11 for i in (4, 8, 12)},
                         program_digest=panels.digest(self.program))
        site = dict(progress=True, late_write_safe=True, disjoint_state=True, edge='free')
        self.policy = dict(credits=2, lifetime='per_group', uses=3, sites=[site.copy() for _ in range(3)])
        self.groups = [[0], [1], [4, 2], [3], [5], [8, 6], [7], [9], [12, 10], [11], [13], [14], [15]]
        self.names = names

    def schedule(self, groups):
        prefix = []
        events = []
        for group in groups:
            for role in group:
                name = self.names[role]
                prefix.append(name)
                events.extend([dict(kind='configure', task=name), dict(kind='issue', task=name)])
            events.append(dict(kind='wait', rule='all', covers=prefix.copy()))
        return dict(self.plan, events=events)

    def test_ordered_prefix_and_drain(self):
        plan = self.schedule(self.groups)
        groups, selection = panels.groups_for(self.program, plan, self.policy)
        self.assertEqual((groups, selection['mask']), (self.groups, '111'))
        changed = deepcopy(plan)
        changed['events'][10]['covers'].sort()
        for bad in [changed, dict(plan, events=plan['events'][:-1]),
                    self.schedule([[1], [0]] + groups[2:]),
                    self.schedule(groups[:2] + [[2, 4]] + groups[3:])]:
            with self.assertRaises(ValueError):
                panels.groups_for(self.program, bad, self.policy)

    def test_missing_contract_or_credit(self):
        plan = self.schedule(self.groups)
        for policy in [dict(self.policy, uses=2), dict(self.policy, credits=2.0),
                       dict(self.policy, lifetime='once')]:
            with self.assertRaises(ValueError):
                panels.groups_for(self.program, plan, policy)
        self.policy['sites'][2]['late_write_safe'] = None
        with self.assertRaises(ValueError):
            panels.groups_for(self.program, plan, self.policy)

    def test_plan_binding(self):
        plan = self.schedule(self.groups)
        for bad in [dict(plan, load_tr=dict(plan['load_tr'], t8=9)),
                    dict(plan, compiler_only=1), dict(plan, applied_to_IR=True),
                    dict(plan, program_digest='f' * 64)]:
            with self.assertRaises(ValueError):
                panels.groups_for(self.program, bad, self.policy)
