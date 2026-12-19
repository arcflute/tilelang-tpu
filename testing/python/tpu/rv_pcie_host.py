# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Dry preview and a local memory implementation of the N2 host experiment.

No runtime adapter, device lookup, command runner or real ticket format.
"""
from dataclasses import dataclass
from pathlib import Path
import os
import re
import select
import struct

from rv_once import exclusive, fingerprint, wire
from rv_pcie_elf import Image, require
from rv_pcie_host_check import completion


PAIR = ('S_desc', 'G_late')
TARGET = 'tpu -keys=tpu -mcpu=bm1690e -tpu-programming-model=rv'
FRAME = 768
GUARD = 128
UNSET = ('logical_id', 'pci_bdf', 'runtime', 'firmware', 'window', 'owner',
         'internal_limit', 'external_limit')
FAKE_DEVICE = 'STUB:private-memory'


def description(modules, inputs):
    require(set(modules) == set(PAIR) and len(set(modules.values())) == 2, 'module identities')
    require(set(inputs) == {'A', 'B', 'RNE', 'RTZ', 'RUP', 'RDN'}, 'row identities')
    require(all(re.fullmatch('[0-9a-f]{64}', v) for v in (*modules.values(), *inputs.values())),
            'invalid digest')
    return dict(schema='rv-pcie-preview-v1', target=TARGET, modules=modules.copy(), inputs=inputs.copy(),
                abi=dict(name='main_kernel', offsets=[0, 8, 16], encoding='<QQQ', grid=[1, 1]),
                sequence=list(PAIR), wait_after={k: [i for i in range(1, 9)
                                                    if k == PAIR[0] or i != 3] for k in PAIR},
                wrapper_waits=1, copies=['A', 'B', 'C'], bytes=FRAME, payload_offset=GUARD,
                stop='first fault or incomplete retirement blocks all successors',
                site=dict.fromkeys(UNSET), execution_allowed=False)


def preview(images, expected, inputs):
    """expected comes from the independently retained pair build record."""
    plan = description(expected, inputs)
    require(set(images) == set(PAIR), 'missing artifact')
    for key, b in images.items():
        image = Image(b, linked=True)
        image.kernel(key)
        require(image.digest == expected[key], 'different linked artifact')
    return plan


def arguments(bases):
    # This pair encodes only bits 47..0. Reject even a partially unrepresentable
    # frame. A tagged allocation would need a separate, proven translation.
    require(type(bases) in (list, tuple) and len(bases) == 3
            and all(type(a) is int and 0 < a <= 2**48-FRAME
                    and a % GUARD == 0 for a in bases), 'allocation')
    require(all(abs(a-b) >= FRAME for i, a in enumerate(bases) for b in bases[:i]), 'overlap')
    return struct.pack('<QQQ', *(a+GUARD for a in bases))


def payload(b):
    return b[GUARD:-GUARD]


def difference(got, ref):
    require(len(got) == len(ref) == 512, 'tensor size')
    mismatch = [[], []]
    for i, (a, b) in enumerate(zip(struct.unpack('<256H', got), struct.unpack('<256H', ref))):
        if a != b:
            row, col = divmod(i, 64)
            mismatch[col//32].append([row, col, b, a])
    return dict(count=[len(v) for v in mismatch], first=[v[0] if v else None for v in mismatch])


def check_frames(sent, returned, rows):
    require(len(sent) == len(returned) == 3 and
            all(type(b) is bytes and len(b) == FRAME for b in (*sent, *returned)), 'frame count or size')
    require(all((a[:GUARD], a[-GUARD:]) == (b[:GUARD], b[-GUARD:])
                for a, b in zip(sent, returned)), 'guard')
    require(sent[:2] == returned[:2] and [payload(x) for x in sent[:2]] == [rows['A'], rows['B']],
            'input changed')
    c = payload(returned[2])
    initial = payload(sent[2])
    require(all(c[i:i+2] != initial[i:i+2] for i in range(0, 512, 2)), 'sentinel')
    return {name: difference(c, rows[name]) for name in ('RNE', 'RTZ', 'RUP', 'RDN')}


@dataclass(frozen=True)
class Stub:
    """Fault injection at a named boundary. Only synthetic handles exist."""
    fault: str = ''
    identity: str = FAKE_DEVICE

    def allocate(self, index):
        base = (index+1)*1024
        return 1024 if self.fault == 'overlap' else base

    def compute(self, memory, block):
        a, b, c = struct.unpack('<QQQ', block)
        x, y = [struct.unpack('<256e', payload(memory[p-GUARD])) for p in (a, b)]
        out = struct.pack('<256e', *(u+v for u, v in zip(x, y)))
        dst = memory[c-GUARD]
        memory[c-GUARD] = dst[:GUARD] + out + dst[-GUARD:]

    def read(self, memory, base, index):
        data = memory[base]
        if index == 0 and self.fault == 'input':
            return data[:GUARD] + bytes([data[GUARD] ^ 1]) + data[GUARD+1:]
        if index == 2:
            if self.fault == 'missing':
                return None
            if self.fault == 'short':
                return data[:-1]
            if self.fault == 'sentinel':
                return data[:GUARD] + b'\x00\x7e' + data[GUARD+2:]
            if self.fault in ('guard', 'output'):
                pos = -1 if self.fault == 'guard' else GUARD+64
                buf = bytearray(data)
                buf[pos] ^= 1
                return bytes(buf)
        return data


class Halt(Exception):
    pass


def _attempt(root, plan, key, rows, backend):
    events = []
    state = dict(domain='STUB', protocol='allocations-first-v2', variant=key,
                 artifact=plan['modules'][key], events=events,
                 internal_commands='UNKNOWN', device_completion='UNKNOWN', sent=[], returned=[])
    fault = backend.fault

    def record(kind, **fields):
        events.append(dict(step=len(events), event=kind, **fields))

    def api(name, *args, rc=0):
        record('enter', api=name, args=list(args))
        record('return', api=name, rc=rc)
        if type(rc) is not int or rc != 0:
            raise Halt(name)

    packet = dict(domain='STUB', binding=fingerprint(wire(plan)), variant=key)
    phase = 'NOT_DISPATCHED'
    try:
        if os.path.lexists(root/('closed-' + key)):
            raise FileExistsError('closed')
        exclusive(root/('stub-' + key), packet)
        record('budget', **packet)
        if fault == 'spent':
            raise Halt('interrupted')
        api('Init')
        api('SetDevice', backend.identity)
        api('StreamCreate', 'stream')
        record('enter', api='KernelLoadModuleFile', args=[state['artifact'], 'stream'])
        handle = None if fault == 'module' else 'stub-module'
        record('return', api='KernelLoadModuleFile', handle=handle)
        if not handle:
            raise Halt('null module')
        record('loaded')
        sent, memory, bases = [], {}, []
        for i in range(3):
            base = backend.allocate(i)
            api('Malloc', base, FRAME, 0)
            bases.append(base)
        block = arguments(bases)
        for i, (key_in, base) in enumerate(zip('ABC', bases)):
            data = rows[key_in] if i != 2 else b'\x00\x7e'*256
            if i == 2 and any(data[j:j+2] == rows[r][j:j+2]
                              for j in range(0, 512, 2) for r in ('RNE', 'RTZ', 'RUP', 'RDN')):
                raise Halt('sentinel collision')
            frame = os.urandom(GUARD) + data + os.urandom(GUARD)
            api('MemcpyS2D', base, key_in, FRAME, fingerprint(frame))
            sent.append(frame)
            state['sent'].append(frame.hex())
            memory[base] = frame
        if fault == 'abi':
            block = block[8:] + block[:8]
        if struct.unpack('<QQQ', block) != tuple(a+GUARD for a in bases):
            raise Halt('pointer binding')
        if fault == 'diagnostic':
            raise Halt('unexpected diagnostic')
        record('approved', block=block.hex())
        if fault == 'approved':
            raise Halt('missing handoff')
        record('handoff')
        phase = 'UNKNOWN'
        if fault == 'handoff':
            raise Halt('missing call evidence')
        record('enter', api='KernelLaunch', args=[handle, 'main_kernel', block.hex(), 24, 1, 1, 'stream'])
        if fault == 'begin':
            raise Halt(fault)
        if fault == 'timeout':
            # Hold a local pipe open without writing a return record.
            reader, writer = os.pipe()
            try:
                if not select.select([reader], [], [], 0.02)[0]:
                    raise Halt('timeout')
                raise Halt('unexpected pipe activity')
            finally:
                os.close(reader)
                os.close(writer)
        backend.compute(memory, block)
        rc = 2 if fault == 'launch' else 0
        record('return', api='KernelLaunch', rc=rc)
        if rc:
            raise Halt('launch')
        api('StreamSynchronize', 'stream', rc=1 if fault == 'stream' else 0)
        record('stream_returned')
        api('EventCreate', 'event')
        api('EventRecord', 'event', 'stream')
        api('StreamWaitEventSync', 'stream', 'event', rc=1 if fault == 'event' else 0)
        record('simulated_completion')
        phase = 'READBACK_FAILURE'
        api('EventFree', 'event', 'stream')
        returned = []
        for i, (letter, base) in enumerate(zip('ABC', bases)):
            frame = backend.read(memory, base, i)
            api('MemcpyD2S', letter, base, FRAME)
            if type(frame) is not bytes or len(frame) != FRAME:
                raise Halt('incomplete frame')
            record('frame', label=letter, digest=fingerprint(frame))
            state['returned'].append(frame.hex())
            returned.append(frame)
        state['comparison'] = check_frames(sent, returned, rows)
        if state['comparison']['RNE']['count'] != [0, 0]:
            phase = 'NUMERIC_FAILURE'
            raise Halt('output')
        phase = 'CLEANUP_FAILURE'
        for base in bases:
            api('Free', base, 0, rc=1 if fault == 'free' else 0)
            del memory[base]
        api('KernelUnloadModule', handle, 'stream', rc=1 if fault == 'cleanup' else 0)
        api('StreamDestroy', 'stream', rc=1 if fault == 'destroy' else 0)
        record('clean')
        state['result'] = 'STUB_PASS'
    except FileExistsError:
        state.update(result='DUPLICATE', error='consumed')
        record('latched', reason='consumed')
        return state
    except (Halt, ValueError) as error:
        state.update(result=phase, error=str(error))
        record('latched', reason=str(error))
    record('closed', result=state['result'])
    exclusive(root/('closed-' + key), state)
    return state


def rehearse(root, plan, trusted, rows, *, sequence=PAIR, backend=Stub()):
    """One local serial or paired exercise. A partial spend blocks re-entry."""
    root = Path(root)
    require(root == root.resolve(strict=True) and root.is_dir() and root.stat().st_uid == os.getuid()
            and root.stat().st_mode & 0o077 == 0, 'private stub root')
    require(type(backend) is Stub and backend.identity == FAKE_DEVICE, 'stub identity')
    require(backend.fault in ('', 'spent', 'module', 'overlap', 'abi', 'diagnostic',
                              'approved', 'handoff', 'begin', 'timeout', 'launch', 'stream',
                              'event', 'missing', 'short', 'input', 'sentinel', 'guard',
                              'output', 'free', 'cleanup', 'destroy'), 'unknown fault')
    require(sequence in (PAIR[:1], PAIR) and wire(plan) == wire(trusted), 'comparison changed')
    require(all(type(v) is bytes and len(v) == 512 for v in rows.values()), 'input size')
    require(wire(plan) == wire(description(plan['modules'], {k: fingerprint(v) for k, v in rows.items()})),
            'input or ABI changed')
    results = []
    for k in sequence:
        item = _attempt(root, plan, k, rows, backend)
        results.append(item)
        if item['result'] != 'STUB_PASS':
            break
        claim = completion(trusted, k, rows, item)
        for name, value in (('stub-', claim), ('closed-', item)):
            path = root/(name + k)
            require(path.resolve(strict=True) == path and path.read_bytes() == wire(value),
                    'missing durable record')
    return results
