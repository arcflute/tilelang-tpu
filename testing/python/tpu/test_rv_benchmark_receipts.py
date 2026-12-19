# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Synthetic fixtures only. No files, SDK or card access."""
from copy import deepcopy
import unittest

from rv_benchmark_receipts import block_rows, digest, schedule, verify_rows


class TestReceipts(unittest.TestCase):
    def setUp(self):
        self.catalog = {
            'add' + v: dict(op='add', variant=v, entry='fn' + v, soname=v + '.so',
                            sha256=digest(v), model=digest(v + 'model'),
                            inputs=digest('AB'), rne=digest('C'))
            for v in 'SPG'
        }
        self.context = dict(experiment='fixture', bdf='endpoint-A', domain='STUB',
                            runtime_sha256=digest('runtime'), host_sha256=digest('host'))
        self.args = self.catalog, self.context, 'add'
        self.receipts = []
        for i, req in enumerate(schedule(*self.args), 1):
            self.receipts.append(dict(request=req, trace=digest(i), session=digest(-i),
                                      bindings={k: digest(req) for k in
                                                ('debit', 'load', 'handoff', 'return')},
                                      event1=True, event2=True, clean=True, eof=True, fault=None,
                                      api_pairs=30, frames=list('ABC'), output=req['ref_sha256'],
                                      clock_ns=[10*i, 10*i+1, 10*i+4, 1]))
        self.rows = block_rows(*self.args, self.receipts)

    def test_geometry_is_selected_before_receipts(self):
        large = schedule(*self.args, geometry='panels')
        changed = deepcopy(self.receipts)
        for req, row in zip(large, changed, strict=True):
            self.assertEqual((req['rows'], req['cols'], req['tile_w']), ('2048', '2048', '512'))
            row.update(request=req, bindings=dict.fromkeys(row['bindings'], digest(req)))
        rows = block_rows(*self.args, changed, geometry='panels')
        verify_rows(*self.args, changed, rows, geometry='panels')
        with self.assertRaises(ValueError):
            verify_rows(*self.args, changed, rows)
        with self.assertRaises(ValueError):
            verify_rows(*self.args, self.receipts, self.rows, geometry='panels')
        with self.assertRaises(ValueError):
            verify_rows(*self.args, changed, self.rows, geometry='panels')
        with self.assertRaises(ValueError):
            schedule(*self.args, geometry='auto')

    def test_order_and_stages(self):
        self.assertEqual(len(self.receipts), 45)
        for count, n in ((9, 0), (11, 0), (12, 3), (27, 18), (44, 33), (45, 36)):
            verify_rows(*self.args, self.receipts[:count], self.rows[:n], complete=False)
        self.assertEqual(''.join(r['variant'] for r in self.rows),
                         'SPGPGSGSPSGPGPSPSGPSGGPSSGPGSPPGSSPG')
        verify_rows(*self.args, self.receipts, self.rows)
        with self.assertRaises(ValueError):
            verify_rows(*self.args, self.receipts[:27], self.rows[:18])

    def test_swap_entire_columns(self):
        rows = deepcopy(self.rows)
        for row in rows:
            v = row['variant']
            swap = {'S': 'G', 'P': 'P', 'G': 'S'}[v]
            row['module_sha256'] = self.catalog['add' + swap]['sha256']
        with self.assertRaises(ValueError):
            verify_rows(*self.args, self.receipts, rows)

    def test_row_binding(self):
        for key, value in [('bdf', 'endpoint-B'), ('op', 'sub'), ('elapsed_ns', '1'),
                           ('module_sha256', self.catalog['addS']['model']),
                           ('request_id', self.rows[1]['request_id'])]:
            rows = deepcopy(self.rows)
            rows[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_rows(*self.args, self.receipts, rows)

    def test_reused_receipt_or_bad_closure(self):
        for key, value in [('session', self.receipts[0]['session']), ('frames', list('AB')),
                           ('clean', 1), ('event1', False), ('event2', False), ('fault', 'EOF'),
                           ('bindings', {}), ('clock_ns', [10, 11, 14, True])]:
            receipts = deepcopy(self.receipts)
            receipts[9][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_rows(*self.args, receipts, self.rows)

    def test_coordinated_replacement(self):
        receipts = deepcopy(self.receipts)
        req = receipts[9]['request']
        req['entry'] = self.catalog['addG']['entry']
        receipts[9]['bindings'] = dict.fromkeys(receipts[9]['bindings'], digest(req))
        with self.assertRaises(ValueError):
            verify_rows(*self.args, receipts, self.rows)

    def test_wrong_catalog(self):
        for key, value in [('op', 'sub'), ('variant', 'P'), ('entry', 'fnP'),
                           ('soname', 'G.so'), ('inputs', digest('reversed')),
                           ('sha256', self.catalog['addP']['model'])]:
            catalog = deepcopy(self.catalog)
            catalog['addS'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                schedule(catalog, self.context, 'add')

    def test_fixture_cannot_score_as_hardware(self):
        context = dict(self.context, domain='PCI')
        with self.assertRaises(ValueError):
            verify_rows(self.catalog, context, 'add', self.receipts, self.rows)

    def test_unscored_predecessors_are_required(self):
        for index in (0, 3, 8):
            receipts = deepcopy(self.receipts)
            receipts[index]['event2'] = False
            with self.subTest(index=index), self.assertRaises(ValueError):
                verify_rows(*self.args, receipts, self.rows)
