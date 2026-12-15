# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Pure consumers for a parent-pinned, synthetic transport. No loading or dispatch."""
import re
import struct

from rv_once import fingerprint, require, verify_readback, wire


def check_inputs(payloads, pins, size):
    names = {'A', 'B', 'RNE', 'RTZ', 'RUP', 'RDN'}
    require(type(payloads) is dict and type(pins) is dict
            and set(payloads) == set(pins) == names, 'input/reference set')
    require(type(size) is int and size > 0 and not size % 2, 'payload size')
    for name, data in payloads.items():
        require(type(data) is bytes and len(data) == size
                and fingerprint(data) == pins[name], 'input fingerprint')


def check_trace(trace, names, types, pointer_result):
    """Both the call list and its signatures come from outside the observed log."""
    require(type(trace) is list and len(trace) <= len(names) and set(names) == set(types)
            and names.count(pointer_result) == 1, 'call coverage')
    for i, (name, row) in enumerate(zip(names, trace)):
        require(type(row) is dict and set(row) == {'index', 'name', 'types', 'return'}
                and type(row['index']) is int and row['index'] == i and row['name'] == name
                and wire(row['types']) == wire(types[name]), 'call identity')
        value = row['return']
        require(type(value) is int and (0 < value < 2**64 if name == pointer_result else value == 0),
                'unsuccessful return at '+str(i)+' '+name)
    require(len(trace) == len(names), 'incomplete call log')


def check_block(bases, block, guard, length):
    """Prove payload offsets and separation, including the guard bytes."""
    require(type(bases) is list and len(bases) == 3 and type(block) is bytes and len(block) == 24
            and type(guard) is int and guard > 0 and type(length) is int and length > 0,
            'argument block')
    for base, actual in zip(bases, struct.unpack('<QQQ', block)):
        require(type(base) is int and base > 0 and not base % guard and base+guard == actual
                and base+2*guard+length <= 2**64, 'payload pointer')
    a, b, c = sorted(bases)
    require(min(b-a, c-b) >= 2*guard+length, 'overlapping guarded buffers')


def compare(reply, token, sent, references, guard, columns):
    """Keep transport rejection distinct from a complete numeric mismatch."""
    require(type(columns) is int and columns > 0 and not columns % 2, 'two equal tiles')
    require(type(reply) is dict and type(reply.get('copies')) is list and len(reply['copies']) == 3
            and len(sent) == 3 and all(type(frame) is str and len(frame) == 2*len(initial)
            and re.fullmatch('[0-9a-f]+', frame) for frame, initial in zip(reply['copies'], sent)),
            'noncanonical frame')
    diffs = verify_readback(reply, token, sent, references, guard)
    actual = bytes.fromhex(reply['copies'][-1])[guard:-guard]
    require(not len(actual) % (2*columns), 'whole rows')
    out = {}
    for name, indices in diffs.items():
        first = None
        if indices:
            i = indices[0]
            first = dict(index=i, row=i//columns, column=i%columns,
                         observed=actual[2*i:2*i+2].hex(), expected=references[name][2*i:2*i+2].hex())
        counts = [sum((i % columns)//(columns//2) == t for i in indices) for t in (0, 1)]
        out[name] = dict(first=first, tile=counts, exact=not indices)
    return dict(output=fingerprint(actual), comparisons=out)
