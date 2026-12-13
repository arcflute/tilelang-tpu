# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Narrow fixtures without native imports."""
import importlib
import unittest

from test_rv_mixed import pkg

L = importlib.import_module(pkg.__name__+'.rv_execution_layout')


def row(cost, edges, fits=True):
    return dict(costs=[cost],edges=edges,fits=fits,positions=[0])


class Layout(unittest.TestCase):
    def test_no_trade_of_distinct_constraints(self):
        base = row(10,[[1,2],[3,4]])
        different = row(0,[[5,6]])
        same = row(1,base['edges'])
        fewer = row(8,[[1,2]])
        pool = [base,same,different]
        self.assertIs(L._pick(pool,'dependency','history')[0],base)
        self.assertIs(L._pick(pool+[fewer],'dependency','history')[0],fewer)
        self.assertIs(L._pick(pool+[fewer],'geometry','history')[0],same)
        self.assertIs(L._pick(pool,'geometry','unknown')[0],base)

    def test_end_constraints(self):
        base = row(5,[])
        self.assertIs(L._pick([base,row(0,[],False)],'geometry','history')[0],base)
        with self.assertRaises(ValueError):
            L._pick([row(5,[],False),base],'geometry','history')

    def test_only_explicit_versions(self):
        good = dict(version='synthetic-execution-study-v1',mode='history',policy='geometry',max_end=None)
        L.validate(good)
        for change in (dict(mode='real'),dict(policy='P1'),dict(version=True),dict(max_end=True),
                       dict(execution_allowed=True),dict(max_end=2**32)):
            self.assertRaises(ValueError,L.validate,dict(good,**change))

    def test_malformed_producer_ledger(self):
        E = importlib.import_module(pkg.__name__+'.rv_execution_edges')
        args = dict(comparable=True,delivered=True,normal=True,enabled=True,closed=True)
        for mapping,parents in (({1:1,2:1},()),({1:1},[True])):
            self.assertEqual(E.relation(1,0,0,mapping,implied=parents,**args)[0],'INVALID')
