# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Synthetic, single-spare descriptor policy. Never interpreted by a real provider."""
from .rv_contracts import known
from .rv_mapping_types import wire_equal

VERSION = 'synthetic-load-tr-v1'


def spare(pool):
    """A pool is a test input, never a claim that the ABI grants ownership."""
    masks = ('excluded', 'reserved', 'occupied')
    if (type(pool) is not dict or set(pool) != {'version', 'registers', *masks}
            or pool['version'] != VERSION):
        raise ValueError('descriptor pool scope')
    for key in ('registers', *masks):
        values = pool[key]
        if (type(values) is not list or len(values) > 1 or
                any(type(v) is not int or not 11 <= v <= 31 for v in values) or
                (key != 'registers' and values and values != pool['registers'])):
            raise ValueError('invalid local TR pool or exclusion')
    if pool['registers'] and not any(pool[k] for k in masks):
        return pool['registers'][0]
    return None


def verify_bindings(p, q, c, ctx):
    """Reconstruct demands from operand roles, fixed state and completed groups.

    The beam's one-step lookahead is not called. The result only changes the
    configuration leases of these tasks; their logical memory edges stay intact.
    """
    projection = p.get('projection') or {}
    if not isinstance(projection, dict):
        raise ValueError('invalid projection')
    if 'descriptor_pool' not in projection:
        if 'load_tr' in q or 'descriptor_pool' in ctx:
            raise ValueError('unexpected descriptor mapping')
        return {}
    pool = projection['descriptor_pool']
    reg = spare(pool)
    if (ctx['domain'] != 'synthetic_test' or c['kind'] != 'synthetic'
            or not wire_equal(pool, ctx.get('descriptor_pool'))
            or p['scope']['programming_model'] != 'rv'
            or p['scope']['code_id'] != 'projection:' + projection['source_program_digest']
            or known(c['facts']['configuration_capture_at_issue'], c) is not False
            or 'configuration_read_complete_on_issue_return' in c['facts']
            or len(p['tasks']) > 32 or len(q['events']) > 128):
        raise ValueError('nonconservative or unbound descriptor scope')
    tasks = {t['name']:t for t in p['tasks']}
    group, issued, expected = [], [], {}
    pending = None
    for e in q['events']:
        if e['kind'] == 'configure':
            if pending is not None or e['task'] in issued:
                raise ValueError('duplicate descriptor')
            pending = e['task']
        elif e['kind'] == 'issue':
            if pending is None or pending != e['task'] or len(group) >= 2:
                raise ValueError('unpaired descriptor')
            t = tasks[pending]
            operands = [(a['space'], a['mode']) for a in t['accesses']]
            role = { (('GMEM',1),('LMEM',2)): 'load', (('LMEM',1),('GMEM',2)): 'store',
                     (('LMEM',2),('LMEM',1),('LMEM',1)): 'add'}[tuple(operands)]
            regs = {'load': {'GR32','TR9'}, 'store': {'TR8','GR32'},
                    'add': {'TR8','TR9','TR10','CFG:satu','CFG:round_mode'}}[role]
            if (t['operation'] != ('tl.tpu.add' if role == 'add' else 'tl.tpu.copy')
                    or len(t['states']) != len(regs)
                    or {s['storage'] for s in t['states'] if s['mode'] == 3} != {'state:'+k for k in regs}):
                raise ValueError('unrecognized descriptor role')
            group.append((pending, role))
            issued.append(pending)
            pending = None
        elif e['kind'] == 'wait':
            if (pending is not None or not group or e.get('coverage_model') != 'all_prior_tasks'
                    or e.get('rule') != 'all' or not wire_equal(e.get('covers'), issued)):
                raise ValueError('descriptor group boundary')
            if len(group) == 2:
                if reg is None or [k for _, k in group] != ['load','add']:
                    raise ValueError('unresolved conservative configuration collision')
                expected[group[0][0]] = reg
            group = []
        else:
            raise ValueError('unsupported descriptor event')
    if group or pending is not None or set(issued) != set(tasks):
        raise ValueError('missing configuration or drain')
    if not wire_equal(q.get('load_tr', {}), expected) or ('load_tr' in q and not expected):
        raise ValueError('descriptor allocation mismatch')
    return expected


def check_native(p, q, c, ctx, events, stem):
    """Check the emitted request against the registered source identities."""
    import json
    regs = verify_bindings(p, q, c, ctx)
    tasks = {t['name']:(i,t) for i,t in enumerate(p['tasks'])}
    order = []
    if len(events) != len(q['events']):
        raise ValueError('native descriptor count')
    for index, event in enumerate(q['events']):
        kind = event['kind']
        if kind == 'wait':
            expected = dict(kind=kind, coverage='all_prior_tasks', event_id=str(index),
                            node_index=str(len(order)), covers=','.join(map(str, sorted(order))))
        else:
            name = event['task']
            i,t = tasks[name]
            dst = 9 if t['accesses'][0]['space']=='GMEM' else 0
            expected = dict(kind=kind, task=name, origin=t['origin'], source_ordinal=str(i),
                            node_index=str(len(order)),
                            iteration=json.dumps(t['iteration'],separators=(',',':')),
                            pool=VERSION+':'+str(spare(ctx['descriptor_pool'])),
                            load_tr=str(regs.get(name, dst)))
            expected['span'] = stem+str(i)+'|'+'|'.join(
                expected[k] for k in ('task','origin','iteration','pool'))
            if kind == 'issue':
                order.append(i)
        if not wire_equal(events[index],expected):
            raise ValueError('native descriptor mismatch at '+str(index))
