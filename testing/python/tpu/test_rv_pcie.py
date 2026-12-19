# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Synthetic cases only. No host driver or device compiler needed."""
from copy import deepcopy
import importlib
import importlib.util
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from rv_pcie_host import (PAIR, Stub, arguments, description, difference,
                          fingerprint, rehearse)
from rv_pcie_elf import Image
from rv_pcie_host_check import completion
from test_rv_descriptor_order import request
from test_rv_order import pool, pkg


def isolated():
    tmp = TemporaryDirectory()
    return tmp, Path(tmp.name).resolve()


def sample():
    rows = {k: bytes(512) for k in ('A', 'B', 'RNE', 'RTZ', 'RUP', 'RDN')}
    plan = description({k: fingerprint(('STUB:' + k).encode()) for k in PAIR},
                       {k: fingerprint(b) for k, b in rows.items()})
    return plan, rows


class TestDevice(unittest.TestCase):
    def test_closed_purpose(self):
        checks = importlib.import_module(pkg.__name__ + '.rv_pcie_pair_check')
        cfg = request()
        cfg['descriptor_pool'] = pool(11)
        cfg['pcie_pair_study'] = dict(
            version=checks.VERSION, purpose=checks.PURPOSE, domain='synthetic_test',
            late_writes_preserve_dma=True, no_async_config_writers=True,
            numeric_state_disjoint=True)
        checks.validate_request(cfg)
        for field, value in [('version', 'rv-order-v2'), ('purpose', 'MODEL_TEST_SOURCE'),
                             ('domain', 'real'), ('late_writes_preserve_dma', 1),
                             ('no_async_config_writers', False), ('parallel', True)]:
            bad = deepcopy(cfg)
            bad['pcie_pair_study'][field] = value
            with self.assertRaises(ValueError):
                checks.validate_request(bad)
        with self.assertRaises(ValueError):
            checks.validate_request(dict(cfg, first_pair_study={}))

    def test_device_argv(self):
        location = Path(__file__).resolve().parents[3]/'tilelang/jit/adapter/rv_pcie_build.py'
        spec = importlib.util.spec_from_file_location('device_build', location)
        build = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(build)
        layout = SimpleNamespace(ppl_helper_source='helper.c', firmware_archive='a.a')
        ordinary = build.device_commands('cc', layout, 'd', ['-DX'], ['-Ix'])
        self.assertEqual(ordinary[0], ['cc', '-DX', '-Dlibkernel_EXPORTS', '-Ix', '-O3',
                                       '-DNDEBUG', '-fPIC', '-flto', '-c', 'd/kernel.c',
                                       '-o', 'd/kernel.o'])
        self.assertEqual(ordinary[-1], ['cc', '-shared', '-fPIC', '-flto', '-Wl,--no-undefined',
                                        '-Wl,-soname,libkernel.so', '-o', 'd/libkernel.so',
                                        'd/kernel.o', 'd/ppl_helper.o', '-Wl,--whole-archive',
                                        'a.a', '-Wl,--no-whole-archive', '-Wl,-s', '-ldl', '-lm'])
        evidence = build.device_commands('cc', layout, 'd', [], [], keep_evidence=True)
        self.assertTrue(all('-flto=1' in args for args in evidence))

    def test_truncated_or_foreign(self):
        for machine in (62, 243):
            with self.assertRaises(ValueError):
                Image(b'\x7fELF\x02\x01\x01' + bytes(9) + struct.pack('<HH', 3, machine), linked=True)


class TestHost(unittest.TestCase):
    def setUp(self):
        self.tmp, self.root = isolated()
        self.addCleanup(self.tmp.cleanup)
        self.plan, self.rows = sample()

    def drive(self, fault='', **kwargs):
        return rehearse(self.root, self.plan, deepcopy(self.plan), self.rows,
                         backend=Stub(fault), **kwargs)

    def test_arguments(self):
        self.assertEqual(struct.unpack('<QQQ', arguments([1024, 2048, 4096])), (1152, 2176, 4224))
        for b in (0, 1024, 1152, 2049, True, 2**64-128):
            with self.assertRaises(ValueError):
                arguments([1024, b, 4096])

    def test_order_and_consumption(self):
        with self.assertRaises(ValueError):
            self.drive(sequence=PAIR[::-1])
        good = self.drive()
        self.assertEqual([(r['variant'], r['result']) for r in good],
                         [(k, 'STUB_PASS') for k in PAIR])
        self.assertEqual(self.drive()[0]['result'], 'DUPLICATE')

    def test_partial_consumption(self):
        r, = self.drive('spent')
        self.assertEqual(r['result'], 'NOT_DISPATCHED')
        self.assertEqual(self.drive()[0]['result'], 'DUPLICATE')

    def test_identity(self):
        for identity in ('', None, '0'):
            with self.assertRaises(ValueError):
                rehearse(self.root, self.plan, self.plan, self.rows, backend=Stub(identity=identity))
        bad = deepcopy(self.plan)
        bad['modules'] = dict(zip(PAIR, reversed(list(bad['modules'].values()))))
        with self.assertRaises(ValueError):
            rehearse(self.root, bad, self.plan, self.rows)
        self.assertFalse(list(self.root.iterdir()))

    def test_first_fault(self):
        for fault in ('module', 'overlap', 'abi', 'diagnostic', 'approved', 'handoff', 'begin',
                      'timeout', 'launch', 'stream', 'event', 'missing', 'short', 'input',
                      'guard', 'sentinel', 'output', 'free', 'cleanup', 'destroy'):
            with self.subTest(fault=fault):
                root = self.root/fault
                root.mkdir(mode=0o700)
                r, = rehearse(root, self.plan, self.plan, self.rows, backend=Stub(fault))
                self.assertNotEqual(r['result'], 'STUB_PASS')
                self.assertEqual(r['events'][-2]['event'], 'latched')
                self.assertFalse((root/'stub-G_late').exists())
                if r['result'] == 'UNKNOWN':
                    self.assertFalse(any(e.get('api') in ('Free', 'EventFree', 'KernelUnloadModule')
                                         for e in r['events']))

    def test_incomplete_predecessor(self):
        result, = self.drive(sequence=PAIR[:1])
        for label in ('clean', 'handoff', 'simulated_completion', 'closed'):
            item = deepcopy(result)
            item['events'] = [e for e in item['events'] if e['event'] != label]
            with self.assertRaises(ValueError):
                completion(self.plan, PAIR[0], self.rows, item)
        for field in ('sent', 'returned'):
            item = deepcopy(result)
            item[field].pop()
            with self.assertRaises(ValueError):
                completion(self.plan, PAIR[0], self.rows, item)
        item = deepcopy(result)
        next(e for e in item['events'] if 'rc' in e)['rc'] = False
        with self.assertRaises(ValueError):
            completion(self.plan, PAIR[0], self.rows, item)
        completion(self.plan, PAIR[0], self.rows, result)

    def test_columns(self):
        got = bytearray(512)
        got[2*32] = got[2*192] = got[2*193] = 1
        self.assertEqual(difference(got, bytes(512)),
                         dict(count=[2, 1], first=[[3, 0, 0, 1], [0, 32, 0, 1]]))
