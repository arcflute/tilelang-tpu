# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Synthetic direct-address and call-order regressions."""
import copy
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rv_pcie_audit import direct_ranges
from rv_pcie_host import PAIR, arguments, description, fingerprint, rehearse
from rv_pcie_host_check import completion


def globals_for_tiles():
    words = []
    for role, offset in zip('ABACBC', (0, 0, 64, 0, 64, 64)):
        src = [role, hex(offset)] if offset else role
        operands = [['or', ['bits', src, '0x2f', '0x0'], '0x1030000000000000'],
                    '0x1000400010020', '0x10000000040', '0x4000000001']
        for cmd, arg in zip(('0xe20c05b', '0xe60c05b', '0xe80c05b', '0xe70c05b'), operands):
            words.append(dict(word=cmd, sr=[0, arg]))
    return words


class DirectAddressTests(unittest.TestCase):
    def setUp(self):
        self.bases = [1024, 2048, 3072]
        self.words = globals_for_tiles()

    def test_last_byte_and_adjacency(self):
        bases = [128, 896, 2**48-768]
        spans = direct_ranges(bases, arguments(bases), self.words)
        self.assertEqual(len(spans), 24)
        for key, row, tile, lo, hi in spans:
            self.assertEqual(lo, bases['ABC'.index(key)] + 128*(1+row) + 64*tile)
            self.assertEqual(hi, lo+64)
        self.assertEqual(spans[-1][-1], 2**48-128)

    def test_alias_wrap_and_frame_edges(self):
        for c in (1024, 1408, 2688, 2**48+1024, 2**48-384, 2**48-640,
                  2**64-128, 2**64, -128, False, 0, 3073, 3072.0, '3072'):
            b = self.bases[:2] + [c]
            with self.subTest(c=c), self.assertRaises(ValueError):
                arguments(b)
            packet = struct.pack('<QQQ', 1152, 2176, (int(c)+128) % 2**64)
            with self.subTest(c=c), self.assertRaises(ValueError):
                direct_ranges(b, packet, self.words)

    def test_packet_and_global_order(self):
        block = arguments(self.bases)
        for bad in (block[:-1], block + b'x', block[8:] + block[:8], struct.pack('<QQQ', *self.bases)):
            with self.assertRaises(ValueError):
                direct_ranges(self.bases, bad, self.words)
        for index, change in [(0, '0x1'), (1, '0x0'), (2, '0x10000000041'),
                              (3, '0x0'), (8, self.words[0]['sr'][1])]:
            words = copy.deepcopy(self.words)
            words[index]['sr'][1] = change
            with self.assertRaises(ValueError):
                direct_ranges(self.bases, block, words)
        self.words[0]['sr'][1][-1] = '0x1030000000000001'
        with self.assertRaises(ValueError):
            direct_ranges(self.bases, block, self.words)

    def test_preflight_and_legacy_reader(self):
        rows = {k: bytes(512) for k in ('A', 'B', 'RNE', 'RTZ', 'RUP', 'RDN')}
        plan = description({k: fingerprint(k.encode()) for k in PAIR},
                           {k: fingerprint(v) for k, v in rows.items()})
        with TemporaryDirectory() as tmp:
            item, = rehearse(Path(tmp).resolve(), plan, plan, rows, sequence=PAIR[:1])
        events = item['events']
        i = next(i for i, e in enumerate(events) if e.get('api') == 'Malloc')
        alloc, copy_in = events[i:i+6], events[i+6:i+12]
        self.assertEqual([e['api'] for e in alloc], ['Malloc']*6)
        self.assertEqual([e['api'] for e in copy_in], ['MemcpyS2D']*6)
        for j in range(3):
            events[i+4*j:i+4*j+4] = alloc[2*j:2*j+2] + copy_in[2*j:2*j+2]
        for idx, event in enumerate(events):
            event['step'] = idx
        with self.assertRaises(ValueError):
            completion(plan, PAIR[0], rows, item)
        del item['protocol']
        completion(plan, PAIR[0], rows, item)
        for index in (0, 127, 640, 767):
            bad = copy.deepcopy(item)
            frame = bytearray.fromhex(bad['returned'][2])
            frame[index] ^= 1
            bad['returned'][2] = frame.hex()
            with self.assertRaisesRegex(ValueError, 'guards'):
                completion(plan, PAIR[0], rows, bad)

    def test_poll_operand_and_back_edge(self):
        from rv_pcie_audit import _waits
        wait = dict(pc=12, word='0xae0c05b', sr=[10, '0xdeadbeef'], tag_read=20, recheck=22, poll=28)
        call = dict(pc=28, to='tpu_vsdma_port_poll', args=['0xffffffffffffffff'], tail=False)
        fn = dict(start=8, ret=32, calls=[call], writes=[wait])
        _waits(fn)
        for delta in (dict(recheck=24), dict(tag_read=18), dict(sr=[10, '0x0'])):
            with self.assertRaises(ValueError):
                _waits(dict(fn, writes=[dict(wait, **delta)]))
        for delta in (dict(args=['0x0']), dict(pc=26), dict(tail=True)):
            with self.assertRaises(ValueError):
                _waits(dict(fn, calls=[dict(call, **delta)]))
        _waits(fn)


class TestEvidence(unittest.TestCase):
    def test_pc_relative(self):
        from rv_pcie_audit import _pc_relative

        for upper, lower in ((1, -18), (2, 30), (-1, -4)):
            data = struct.pack('<II', (upper & 0xfffff) << 12 | 0x517,
                               (lower & 4095) << 20 | 0x50513)
            read = memoryview(data)
            self.assertEqual(_pc_relative(lambda _, n: read[:n], 8192, 10, 0x13),
                             8192 + 4096 * upper + lower)
            with self.assertRaises(ValueError):
                _pc_relative(lambda _, n: read[:n], 8192, 11, 0x13)

    def test_capture_origin(self):
        from hashlib import sha256
        from rv_pcie_audit import check_capture

        streams = {'out': b'xyz', 'err': b'!'}
        hashes = {k: sha256(v).hexdigest() for k, v in streams.items()}
        segments = [('out', 1, sha256(b'x').hexdigest(), 1), ('err', 1, hashes['err'], 2),
                    ('out', 2, sha256(b'yz').hexdigest(), 3)]
        check_capture(streams, segments, hashes)
        for parts in (segments[:-1], segments[::-1], segments * 2,
                      [('out', True, segments[0][2], 1)] + segments[1:]):
            with self.assertRaises(ValueError):
                check_capture(streams, parts, hashes)
        with self.assertRaises(ValueError):
            check_capture(streams, segments, dict(hashes, out=sha256(b'other').hexdigest()))

    def test_entry_name_and_start_store(self):
        from rv_pcie_audit import entry_binding

        # Synthetic view with two copies of the same name. The address must
        # come from the registration argument even when both strings agree.
        data = bytearray(512)
        for offset, reg, dest, opcode in [(2, 11, 400, 0x3003), (10, 10, 256, 0x13),
                                          (68, 9, 408, 0x3003)]:
            struct.pack_into('<II', data, offset, reg << 7 | 0x17,
                             (dest - offset) << 20 | reg << 15 | reg << 7 | opcode)
        struct.pack_into('<H', data, 0, 0x4601)
        struct.pack_into('<HHII', data, 104, 0x609c, 0x4705, 0x7ff78793, 0x4ee7a6a3)
        data[256:268] = data[288:300] = b'main_kernel\0'
        relocations = {400: (2, 'main_kernel_wrapper', 0), 408: (2, 'g_firmware_share_info', 0)}
        args = ['0x100', '&main_kernel_wrapper', '0x0']
        store = [112, ['g_firmware_share_info', 3308], '0x1']
        projection = dict(tpu_kernel_register_main_kernel=dict(start=0, calls=[dict(pc=18, args=args)]),
                          main_kernel=dict(start=64, extra=[store], abi=[[116, 16]], calls=[dict(pc=100)]))

        def check():
            return entry_binding(projection, lambda p, n: bytes(data[p:p+n]), relocations)

        self.assertEqual(check(), (256, 112))
        for field, key, value in ((args, 0, '0x0'), (args, 0, '0x120'), (store, 0, 113),
                                  (data, 256, 0), (data, 112, 0), (relocations, 400, relocations[408])):
            saved, field[key] = field[key], value
            with self.assertRaises(ValueError):
                check()
            field[key] = saved
        self.assertEqual(check(), (256, 112))
