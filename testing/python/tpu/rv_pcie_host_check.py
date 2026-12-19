# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Replay a completed local exercise without importing its producer."""
import hashlib
import json
import struct


def encoded(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def completion(plan, member, rows, item):
    """Reconstruct the expected transaction from input bytes and observed bases."""
    require(item.get('result') == 'STUB_PASS' and item.get('domain') == 'STUB'
            and item.get('variant') == member and item.get('artifact') == plan['modules'][member]
            and item.get('device_completion') == item.get('internal_commands') == 'UNKNOWN'
            and 'error' not in item, 'incomplete receipt')
    require({k: sha(v) for k, v in rows.items()} == plan['inputs'], 'changed input')
    require(len(item['sent']) == len(item['returned']) == 3, 'three frames')
    sent, returned = [[bytes.fromhex(b) for b in group] for group in (item['sent'], item['returned'])]
    require(all(len(b) == 768 for b in sent + returned) and sent[:2] == returned[:2], 'input frames')
    require(all(s[:128] == r[:128] and s[-128:] == r[-128:] for s, r in zip(sent, returned)), 'guards')
    require([b[128:640] for b in returned] == [rows[k] for k in ('A', 'B', 'RNE')], 'payload')
    require(sent[2][128:640] == b'\x00\x7e'*256 and all(
        rows[k][i:i+2] != b'\x00\x7e' for k in ('RNE', 'RTZ', 'RUP', 'RDN')
        for i in range(0, 512, 2)), 'initial sentinel')
    bases = [e['args'][0] for e in item['events']
             if e.get('event') == 'enter' and e.get('api') == 'Malloc']
    require(len(bases) == 3 and all(type(a) is int and a > 0 and a % 128 == 0 and a+767 < 1 << 48
                                    for a in bases), 'frame addresses')
    ordered = sorted(bases)
    require(min(ordered[i+1]-ordered[i] for i in range(2)) >= 768, 'overlap')
    packet = b''.join((a+128).to_bytes(8, 'little') for a in bases).hex()
    claim = dict(domain='STUB', binding=sha(encoded(plan)), variant=member)
    events = []

    def add(name, **details):
        events.append(dict(step=len(events), event=name, **details))

    def returned_call(name, *args):
        add('enter', api=name, args=list(args))
        add('return', api=name, rc=0)

    add('budget', **claim)
    returned_call('Init')
    returned_call('SetDevice', 'STUB:private-memory')
    returned_call('StreamCreate', 'stream')
    add('enter', api='KernelLoadModuleFile', args=[item['artifact'], 'stream'])
    add('return', api='KernelLoadModuleFile', handle='stub-module')
    add('loaded')
    # Only the original, unversioned evidence used interleaved copies.
    legacy = 'protocol' not in item
    if not legacy:
        require(item['protocol'] == 'allocations-first-v2', 'unknown protocol')
        for base in bases:
            returned_call('Malloc', base, 768, 0)
    for key, base, data in zip('ABC', bases, sent):
        if legacy:
            returned_call('Malloc', base, 768, 0)
        returned_call('MemcpyS2D', base, key, 768, sha(data))
    add('approved', block=packet)
    add('handoff')
    returned_call('KernelLaunch', 'stub-module', 'main_kernel', packet, 24, 1, 1, 'stream')
    returned_call('StreamSynchronize', 'stream')
    add('stream_returned')
    returned_call('EventCreate', 'event')
    returned_call('EventRecord', 'event', 'stream')
    returned_call('StreamWaitEventSync', 'stream', 'event')
    add('simulated_completion')
    returned_call('EventFree', 'event', 'stream')
    for key, base, data in zip('ABC', bases, returned):
        returned_call('MemcpyD2S', key, base, 768)
        add('frame', label=key, digest=sha(data))
    for base in bases:
        returned_call('Free', base, 0)
    returned_call('KernelUnloadModule', 'stub-module', 'stream')
    returned_call('StreamDestroy', 'stream')
    add('clean')
    add('closed', result='STUB_PASS')
    require(encoded(item['events']) == encoded(events), 'call or cleanup history')
    reference = struct.unpack('<256H', rows['RNE'])
    score = {}
    for key in ('RNE', 'RTZ', 'RUP', 'RDN'):
        words = struct.unpack('<256H', rows[key])
        groups = [[], []]
        for i, v in enumerate(words):
            if v != reference[i]:
                groups[i//32 % 2].append([i//64, i%64, v, reference[i]])
        score[key] = dict(count=list(map(len, groups)), first=[g[0] if g else None for g in groups])
    require(encoded(score) == encoded(item['comparison']), 'reported differences')
    return claim
