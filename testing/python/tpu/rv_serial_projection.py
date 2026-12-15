# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""CPU-only counterexamples for two input loads, ordered Add and a store per tile."""
import struct


def project(points, inputs, *, rows, columns, width):
    """Interpret complete serial tiles. Keep computing after a stale read for diagnosis.

    Uses a single-consumer logical value per input tile. The observed address may
    contain a different version. A lost version is never recovered from the
    reference when computing the damaged output.
    """
    if (not all(type(n) is int and n > 0 for n in (rows, columns, width))
            or columns % width or len(points) != 4*(columns//width)):
        raise ValueError('whole tiles')
    count = rows*columns
    arrays = {k: struct.unpack(f'<{count}e', inputs[k]) for k in ('A', 'B')}
    output = [None]*count
    memory, live, findings = {}, {}, []
    loaded = set()
    starts = range(0, 2*columns, 2*width)
    iters = iter(starts)
    current = None

    def indices(offset):
        if type(offset) is not int or offset not in starts:
            raise ValueError('global offset')
        return [r*columns+offset//2+i for r in range(rows) for i in range(width)]

    def write(address, value, numbers):
        if type(address) is not int or address < 0 or address % (width*2):
            raise ValueError('local address')
        if address in live:
            findings.append((rank, 'overwrite', address, live[address], value))
        memory[address] = value, numbers
        live[address] = value

    def read(address, expected):
        if type(address) is not int or address not in memory:
            raise ValueError('undefined local source')
        observed, numbers = memory[address]
        if observed != expected or live.get(address) != expected:
            findings.append((rank, 'source', address, observed, expected))
        if live.get(address) == observed and observed[1] == expected[1]:
            del live[address]
        return numbers

    for rank, event in enumerate(points):
        op, args = event['op'], event['parameters']
        if op == 'rvt_dma_ld':
            (source, offset), target = args
            if source not in arrays or (source, offset) in loaded:
                raise ValueError('unexpected load')
            loaded.add((source, offset))
            write(target, (source, offset), [arrays[source][i] for i in indices(offset)])
        elif op == 'rvt_fadd':
            left, right, target = args
            current = next(iters, None)
            if current is None:
                raise ValueError('excess Add')
            x, y = read(left, ('A', current)), read(right, ('B', current))
            values = [struct.unpack('<e', struct.pack('<e', a+b))[0] for a, b in zip(x, y)]
            write(target, ('C', current), values)
        elif op == 'rvt_dma_st':
            slot, (dest, offset) = args
            if dest != 'C' or current != offset:
                raise ValueError('writeback order')
            values = read(slot, ('C', offset))
            for i, x in zip(indices(offset), values):
                if output[i] is not None:
                    raise ValueError('duplicate write')
                output[i] = x
            current = None
        else:
            raise ValueError('unsupported arithmetic')
    if None in output or live or len(loaded)*width != 2*columns:
        raise ValueError('incomplete value flow')
    return struct.pack(f'<{count}e', *output), findings
