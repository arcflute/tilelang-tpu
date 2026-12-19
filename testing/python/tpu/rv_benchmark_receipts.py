# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Pure consumer for a fresh-process, single-endpoint binary comparison.

The board catalog and experiment context must come from independent archives.
A caller verifies raw streams, readback frames and process closure before
constructing the projections consumed here. This module has no dispatch path.
"""
import hashlib
import json
import re

ORDERS = 'SPG PGS GSP SGP GPS PSG PSG GPS SGP GSP PGS SPG'.split()
ORDER = 'SPG' * 3 + ''.join(ORDERS)
CLOCK = 'HOST_LAUNCH_TO_E1'
_GEOMETRY = {'small': ('4', '160', '32'), 'panels': ('2048', '2048', '512')}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _hash(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _wire(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(_wire(value).encode()).hexdigest()


def schedule(catalog, context, op, *, geometry='small'):
    """Bind the ordered requests to the board artifacts before seeing a CSV."""
    _require(geometry in _GEOMETRY, 'explicit comparison geometry')
    height, width, tile_w = _GEOMETRY[geometry]
    _require(op in ('add', 'sub', 'mul'), 'operator')
    _require(set(context) == {'experiment', 'bdf', 'runtime_sha256', 'host_sha256', 'domain'}
             and all(type(v) is str and v for v in context.values())
             and context['domain'] in ('STUB', 'PCI')
             and _hash(context['runtime_sha256']) and _hash(context['host_sha256']), 'context')
    group = [catalog[op + v] for v in 'SPG']
    for v, item in zip('SPG', group, strict=True):
        _require(item['op'] == op and item['variant'] == v, 'board role')
        _require(all(_hash(item[k]) for k in ('sha256', 'model', 'inputs', 'rne')), 'identity')
        _require(all(type(item[k]) is str and item[k] for k in ('soname', 'entry')), 'name')
    images = {item[k] for item in group for k in ('sha256', 'model')}
    _require(len(images) == 6 and all(len({i[k] for i in group}) == 3
                                     for k in ('soname', 'entry')), 'image alias')
    _require(len({(i['inputs'], i['rne']) for i in group}) == 1, 'different data')
    result = []
    for number, v in enumerate(ORDER, 1):
        image = catalog[op + v]
        phase = 'check' if number <= 3 else 'warmup' if number <= 9 else 'score'
        result.append(dict(context, op=op, variant=v, phase=phase, clock=CLOCK, mode='fresh',
                           chip='sg2260e', cores='1', rows=height, cols=width, tile_w=tile_w,
                           dtype='fp16', request_id=f"{context['experiment']}-{op}-{number:02d}",
                           entry=image['entry'], soname=image['soname'],
                           module_sha256=image['sha256'], ab_sha256=image['inputs'],
                           ref_sha256=image['rne']))
    return result


def check_receipt(request, receipt):
    """Check one closed request, including all out-of-band and timing bindings."""
    _require(_wire(receipt['request']) == _wire(request), 'request binding')
    key = digest(request)
    _require(receipt['bindings'] == {k: key for k in ('debit', 'load', 'handoff', 'return')},
             'request changed')
    _require(all(receipt[k] is True for k in ('event1', 'event2', 'clean', 'eof'))
             and receipt['fault'] is None, 'incomplete closure')
    _require(type(receipt['api_pairs']) is int and receipt['api_pairs'] == 30
             and receipt['frames'] == ['A', 'B', 'C']
             and receipt['output'] == request['ref_sha256'], 'incomplete readback')
    _require(all(_hash(receipt[k]) for k in ('trace', 'session')), 'missing trace')
    start, returned, end, resolution = receipt['clock_ns']
    _require(all(type(t) is int and t > 0 for t in (start, returned, end, resolution))
             and start <= returned <= end and start < end, 'timer')
    return end - start


def block_rows(catalog, context, op, receipts, *, geometry='small'):
    """Reconstruct only fully closed blocks. Never score partial blocks or warmups."""
    plan = schedule(catalog, context, op, geometry=geometry)
    _require(len(receipts) <= len(plan), 'extra requests')
    sessions = set()
    previous = None
    rows = []
    for number, receipt in enumerate(receipts, 1):
        req = plan[number - 1]
        elapsed = check_receipt(req, receipt)
        _require(receipt['session'] not in sessions, 'reused session')
        sessions.add(receipt['session'])
        start, _, end, _ = receipt['clock_ns']
        _require(previous is None or start > previous, 'nonserial calls')
        previous = end
        if number <= 9:
            continue
        seq = number - 9
        row = {k: v for k, v in req.items()
               if k not in ('domain', 'host_sha256', 'entry', 'soname', 'phase')}
        rows.append(dict(row, sequence=str(seq), block=str((seq - 1) // 3 + 1),
                         slot=str((seq - 1) % 3 + 1), strict='PASS', out_sha256=receipt['output'],
                         elapsed_ns=str(elapsed)))
    return rows[:len(rows) // 3 * 3]


def verify_rows(catalog, context, op, receipts, rows, *, complete=True, geometry='small'):
    expected = block_rows(catalog, context, op, receipts, geometry=geometry)
    _require(not complete or len(expected) == 36, 'incomplete experiment')
    _require(_wire(rows) == _wire(expected), 'CSV does not match closed requests')
