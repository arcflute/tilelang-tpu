# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Offline consumer for the two-tile PCIe experiment. No device imports.

The input is the ordinary (tracing disabled) path recovered from an image.
Projection consistency does not establish provenance or completion.
"""
from hashlib import sha256
import struct

from rv_pcie_host_check import encoded, require


_LAYOUT = '0x1030000000000000'
_GR_ORDER = (('A', 0), ('B', 0), ('A', 1), ('C', 0), ('B', 1), ('C', 1))
_SYNC = '0xae0c05b'
_PORT = 'tpu_vsdma_port_poll'


def gr_descriptors(writes):
    """Recover global view origins and strides from all four writes per GR32."""
    origins = []
    for i, row in enumerate(writes):
        if row['word'] != '0xe20c05b':
            continue
        part = writes[i:i+4]
        require([x['word'] for x in part] == ['0xe20c05b', '0xe60c05b', '0xe80c05b', '0xe70c05b'],
                'GR32 command order')
        expr, dims, high, low = [x['sr'][1] for x in part]
        require(type(expr) is list and len(expr) == 3 and expr[0] == 'or', 'GR32 expression')
        a, b = expr[1:]
        if a == _LAYOUT:
            a, b = b, a
        require(b == _LAYOUT and type(a) is list and len(a) == 4 and a[0] == 'bits'
                and a[2:] == ['0x2f', '0x0'], 'GR32 field or flags')
        r = a[1]
        if type(r) is list:
            require(len(r) == 2 and r[1] == '0x40', 'column displacement')
            key, tile = r[0], 1
        else:
            key, tile = r, 0
        require(dims == '0x1000400010020' and high == '0x10000000040'
                and low == '0x4000000001', 'global shape or stride')
        origins.append((key, tile))
    require(tuple(origins) == _GR_ORDER, 'ordered global operands')
    return origins


def direct_ranges(bases, packet, writes):
    """Map each observed row/tile to bytes. Do not mask or normalize a pointer."""
    require(type(packet) is bytes and len(packet) == 24 and len(bases) == 3, 'arguments')
    pointers = dict(zip('ABC', struct.unpack('<QQQ', packet)))
    frames = {}
    for role, base in zip('ABC', bases):
        require(type(base) is int and 0 < base and base % 128 == 0, 'allocation')
        end = base + 768
        require(end <= 1 << 48 and pointers[role] == base + 128, 'unencodable or misbound')
        require(all(end <= lo or hi <= base for lo, hi in frames.values()), 'frame overlap')
        frames[role] = (base, end)
    spans = []
    for role, tile in gr_descriptors(writes):
        ptr = pointers[role] + tile * 64
        for row in range(4):
            start = ptr + 128 * row
            end = start + 64
            lo, hi = frames[role]
            require(lo + 128 <= start < end <= hi - 128 and end <= 1 << 48, 'payload boundary')
            spans.append((role, row, tile, start, end))
    expected = [(role, i // 2, i % 2, lo + 128 + 64*i, lo + 192 + 64*i)
                for role, (lo, _) in frames.items() for i in range(8)]
    require(sorted(spans) == expected, 'row or tile coverage')
    return spans


def _schedule(variant):
    # The only permitted difference is a fence in the load/Add pair.
    require(variant in ('S_desc', 'G_late'), 'member')
    drains = [i for i in range(1, 9) if i != 3 or variant == 'S_desc']
    groups = []
    for logical in (0, 1, 4, 2, 3, 5, 6, 7):
        op = logical % 4
        if op < 2:
            tr = 11 if logical == 4 else 9
            addr = 16384 if op else (32768 if logical == 4 else 0)
            group = [('global',), ('local', tr, addr), ('load', tr)]
        elif op == 2:
            group = [('aligned', 8, 32768 if logical == 6 else 0), ('aligned', 9, 16384),
                     ('aligned', 10, 64), ('satu',), ('round',), ('add',)]
        else:
            group = [('local', 8, 64), ('global',), ('store',)]
        groups.append(group + ([('wait',)] if len(groups) + 1 in drains else []))
    return groups, drains


def _commands(variant, writes):
    groups, drains = _schedule(variant)
    fixed = {('wait',): (_SYNC, '0xdeadbeef'), ('satu',): ('0xa00c05b', '0x0'),
             ('round',): ('0xa50c05b', '0x0'), ('add',): ('0xa95345b020034db', None),
             ('load', 9): ('0xe04b05b0200b05b', None), ('load', 11): ('0xe05b05b0200b05b', None),
             ('store',): ('0xe10305b0280345b', None)}
    gr_descriptors(writes)
    expect = [('0xa40c05b', '0xffffffffffffffff')]
    for group in groups:
        for op in group:
            if op in fixed:
                expect.append(fixed[op])
            elif op == ('global',):
                # The independent GR decoder has already consumed these operands.
                require(writes[len(expect)]['word'] == '0xe20c05b', 'GR32 location')
                expect.extend((x['word'], x['sr'][1]) for x in writes[len(expect):len(expect)+4])
            else:
                kind, tr, addr = op
                header = int(_LAYOUT, 16) if kind == 'local' else 1 << 60
                args = [hex(header + addr), '0x1000400010020']
                if kind == 'local':
                    args.extend(['or', ['slli', 'stride'+str(i), '0x20'], 'stride'+str(i+1)]
                                for i in (0, 2))
                for code, arg in zip((0xe0, 0xe3, 0xe5, 0xe4), args):
                    expect.append((hex((code << 20) + 0xc05b + 128*tr), arg))
    got = [(x['word'], x['sr'][1] if x['sr'] is not None else None) for x in writes]
    require(encoded(expect) == encoded(got), 'local operand, command or wait position')
    return drains


def _waits(fn):
    pc = fn['start']
    polls = []
    for item in fn['writes']:
        keys = {'pc', 'word', 'sr'}
        sr = item['sr']
        if sr is not None:
            require(type(sr) is list and len(sr) == 2 and pc < sr[0] < item['pc'], 'parameter store')
        require(pc < item['pc'] < fn['ret'], 'command order')
        pc = item['pc']
        if item['word'] == _SYNC:
            keys.update(('tag_read', 'recheck', 'poll'))
            # This profile uses a compressed load, a 4-byte branch and a
            # compressed all-ones argument before the poll call.
            require(sr[1] == '0xdeadbeef' and pc < item['tag_read']
                    and item['recheck'] == item['tag_read'] + 2
                    and item['poll'] == item['recheck'] + 6 < fn['ret'], 'tag comparison and retry')
            pc = item['poll']
            polls.append(pc)
        require(set(item) == keys, 'unexpected command fields')
    calls = [c for c in fn['calls'] if c['to'] == _PORT]
    require([c['pc'] for c in calls] == polls and all(
        c['args'] == ['0xffffffffffffffff'] and c['tail'] is False for c in calls), 'port poll')


def terminal(variant, projection, stride):
    """Check each member independently, including the conditional start store."""
    body, main, wrapper, register = (projection[k] for k in (
        'example', 'main_kernel', 'main_kernel_wrapper', 'tpu_kernel_register_main_kernel'))
    targets = {}
    for fn in (body, main, wrapper, register):
        require(type(fn['size']) is int and type(fn['start']) is int and type(fn['ret']) is int,
                'function extent')
        for c in fn['calls']:
            place = (c['via'], c['slot'])
            require(all(type(v) is int for v in (c['pc'], *place))
                    and place[0] % 16 == place[1] % 8 == 0
                    and targets.setdefault(c['to'], place) == place, 'inconsistent PLT target')
        require(fn['start'] <= fn['ret'] < fn['start'] + fn['size'], 'function range')
        require(all(fn['start'] <= c['pc'] <= fn['ret'] for c in fn['calls']), 'call site')
        if fn is not main:
            require(fn['extra'] == [] and fn['abi'] == [], 'unexpected memory effect')
    require(len(targets) == len(set(targets.values())), 'shared call target')
    for fn, name in ((register, 'tpu_register_kernel_func'), (wrapper, 'main_kernel')):
        call, = fn['calls']
        require(call['to'] == name and call['tail'] is True and call['pc'] == fn['ret']
                and not fn['writes'] and not fn['branches'], 'tail path')
    args = register['calls'][0]['args']
    require(type(args[0]) is str and args[0].startswith('0x') and 0 < int(args[0], 16) < 1 << 64,
            'registration address')
    require(args[1:] == ['&main_kernel_wrapper', '0x0']
            and wrapper['calls'][0]['args'] == ['abi'], 'registration or ABI')
    start, call, poll = main['calls']
    branch, = main['branches']
    store, = main['extra']
    require(type(store[0]) is int and store[0] % 2 == 0 and store[0] + 4 == branch['to'],
            'word store before ABI loads')
    require(branch['kind'] == 'start' and start['to'] == 'tpu_poll' and start['args'] == []
            and main['start'] < branch['pc'] < branch['fall'] == start['pc'] < store[0]
            < branch['to'] == main['abi'][0][0] and store[1:] == [['g_firmware_share_info', 3308], '0x1'],
            'conditional start')
    require(all(type(pc) is int and type(offset) is int for pc, offset in main['abi'])
            and [offset for _, offset in main['abi']] == [16, 8, 0] and call['to'] == 'example'
            and call['args'] == list('ABC') and poll['to'] == _PORT
            and main['abi'][0][0] < main['abi'][1][0] < main['abi'][2][0] < call['pc']
            and all(c['tail'] is False for c in main['calls']), 'pointer transfer')
    drain, = main['writes']
    require(drain['word'] == _SYNC and call['pc'] < drain['sr'][0], 'final drain')
    _waits(main)
    drains = _commands(variant, body['writes'])
    _waits(body)
    require([c['to'] for c in body['calls']] == ['tpu_aligned_stride']*4 + [_PORT]*len(drains),
            'body calls')
    require(stride['dtype'] == 3 and stride['shape'] == [1, 4, 1, 32]
            and stride['stride'] == [32, 32, 32, 1] and [c[2] for c in stride['calls']] == [32]*3,
            'local stride')
    previous = body['writes'][0]['pc']
    for c, addr in zip(body['calls'], (0, 16384, 32768, 64)):
        dst, mode, src, dtype = c['args']
        require(c['lmem'] == addr and c['shape'] == stride['shape'] and mode == '0x0' and dtype == '0x3'
                and c['tail'] is False and dst[0] == src[0] == 'sp' and int(dst[1], 16)-int(src[1], 16) == 16
                and previous < c['pc'] < body['writes'][1]['sr'][0], 'aligned view')
        previous = c['pc']
    require(len(body['branches']) == 8 and all(b['kind'] == 'optional_trace' and b['paths']
            and all(path[-1] == 'profile_record_pio' for path in b['paths']) for b in body['branches']),
            'unexpected branch')
    return drains


def _pc_relative(read, pc, register, instruction):
    """Decode the two instruction AUIPC plus ADDI/LD form of this build."""
    upper, lower = struct.unpack('<II', read(pc, 8))
    require(upper & 4095 == (register << 7) | 0x17
            and lower & 0xfffff == (register << 15) | (register << 7) | instruction,
            'PC-relative operand')
    return pc + ((upper & ~4095) ^ 0x80000000) - 0x80000000 + ((lower >> 20) ^ 2048) - 2048


def entry_binding(projection, read, relocations):
    """Cross-check a terminal projection using a separately pinned ELF address reader.

    Limited to the ordinary path of the supported RV64 build. Unknown instruction
    forms cannot provide evidence for this projection.
    """
    reg = projection['tpu_kernel_register_main_kernel']
    call, = reg['calls']
    pc = call['pc']
    require(pc == reg['start'] + 18 and read(pc - 18, 2) == b'\x01\x46', 'registration flags')
    slot = _pc_relative(read, pc - 16, 11, 0x3003)
    require(relocations.get(slot) == (2, 'main_kernel_wrapper', 0), 'wrapper relocation')
    addr = _pc_relative(read, pc - 8, 10, 0x13)
    require(0 < addr < 1 << 64 and call['args'][0] == hex(addr)
            and read(addr, 12) == b'main_kernel\0', 'registration name')
    main = projection['main_kernel']
    store, = main['extra']
    # The normal start path reloads the same base after polling. The next
    # instruction after SW is the first 64-bit argument load.
    base = _pc_relative(read, main['start'] + 4, 9, 0x3003)
    require(relocations.get(base) == (2, 'g_firmware_share_info', 0), 'start relocation')
    here = main['abi'][0][0] - 4
    require(type(store[0]) is int and store[0] == here and here % 2 == 0
            and here == main['calls'][0]['pc'] + 12, 'conditional store address')
    reload_base, one, add, sw = struct.unpack('<HHII', read(here-8, 12))
    # C.LD a5,0(s1), C.LI a4,1, ADDI a5,a5,imm, SW a4,disp(a5)
    require((reload_base, one) == (0x609c, 0x4705) and add & 0xfffff == 0x78793
            and sw & 0x1fff07f == 0xe7a023, 'conditional store operands')
    disp = (sw >> 25) << 5 | (sw >> 7) & 31
    offset = ((add >> 20) ^ 2048) - 2048 + (disp ^ 2048) - 2048
    require(offset == 3308 and store[1:] == [['g_firmware_share_info', offset], '0x1'],
            'conditional store destination')
    return addr, here


def check_capture(streams, parts, expected):
    """Consume both original byte streams against independent capture records."""
    require(set(streams) == set(expected) == {'out', 'err'}, 'channels')
    offsets = dict.fromkeys(streams, 0)
    previous = 0
    for ch, n, digest, ts in parts:
        require(ch in offsets and type(n) is int and n > 0 and type(ts) is int and ts >= previous,
                'fragment ordering')
        start = offsets[ch]
        chunk = streams[ch][start:start+n]
        require(len(chunk) == n and sha256(chunk).hexdigest() == digest, 'fragment digest')
        offsets[ch] += n
        previous = ts
    for ch, data in streams.items():
        require(type(data) is bytes and offsets[ch] == len(data)
                and sha256(data).hexdigest() == expected[ch], 'capture coverage or identity')
