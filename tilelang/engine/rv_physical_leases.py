# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Physical V2 definitions. This diagnostic confers no register or execution rights."""
from collections import defaultdict
from copy import deepcopy

from .rv_contracts import digest
from .rv_mapping_types import wire_equal

VERSION = 'mixed-physical-definitions-v1'
# These are questions for each physical generation, including the last one.
GAPS = ('initialized_class', 'kernel_ownership', 'exclusive_through_use', 'implicit_readers',
        'mode_and_dependency_history', 'last_read', 'safe_rewrite', 'return_at_exit')


def _key(real, spec, s, identity):
    return digest([VERSION, real['lifecycle'], real['capability_contract'], real['verification_context'],
                   spec, s['rebound_plan'], s['schedule_after_address'], s['schedule_source'], identity])


def describe(real, spec, shadow, identity, uses):
    """Project the measured use chain. Do not re-label the fixed ABI obligations."""
    root = _key(real, spec, shadow, identity)
    rows, prior = [], {}
    for d in uses['definitions']:
        reg = d['physical']
        changed = reg != d['logical']
        key = [reg, d['generation']]
        nxt = d['next_write']
        rows.append(dict(key=key, previous=prior.get(reg), source=d['ordinal'],
                         task=d['task'], iteration=d['iteration'], origin=d['origin'],
                         role=d['role'], operand=d['operand'], direction=d['direction'],
                         logical=d['logical'], register_class=reg.split(':')[0].rstrip('0123456789'),
                         allocation='synthetic_pool' if changed else 'fixed_emitter',
                         payload=d['payload'], binding=d['binding'], version=d['version'],
                         config=d['configure'], reader=d['issue'], marker=d['wait'],
                         next_write=nxt['event'] if nxt else None,
                         boundary=nxt['relation'] if nxt else 'exit',
                         real={k:'UNKNOWN' for k in GAPS}))
        prior[reg] = key
    waits = [dict(marker=w['event'], prefix=w['prefix'], releases=w['configuration'])
             for w in uses['waits']]
    return deepcopy(dict(version=VERSION, identity=root, pool=spec['context']['descriptor_pool'],
                         generations=rows, synthetic_group_end=waits, real_pending=[x['key'] for x in rows],
                         real_ownership='UNKNOWN', SDK_wait_binding='UNBOUND', execution_allowed=False))


def _need(x, msg):
    if not x:
        raise ValueError(msg)


def check(real, spec, s, cfg, identity, ledger):
    """Decode the protected C and serialized assignment again, without lifetimes()."""
    from .rv_descriptor_check import spare
    from .rv_mixed_completion import decode
    try:
        case = decode(real, spec, s, cfg)
        _need(case['profile']=='P0' and s['kind']=='RV_MIXED_SHADOW_TEXT_UNBOUND_V2'
              and wire_equal(identity, s['source_identity']), 'V2 source')
        pool = case['descriptor_pool']
        extra = spare(pool)
        events = s['rebound_plan']['events']
        _need(wire_equal({k:v for k,v in ledger.items() if k not in
                          ('generations','synthetic_group_end','real_pending')},
                         dict(version=VERSION, identity=_key(real, spec, s, identity), pool=pool,
                              real_ownership='UNKNOWN', SDK_wait_binding='UNBOUND',
                              execution_allowed=False)), 'lease scope')
        by_reg = defaultdict(list)
        names, keys, boundaries = [], [], []
        rows = ledger['generations']
        event = 0
        for group in case['groups']:
            changed = []
            marker = event + 2*len(group)
            for i in group:
                t = real['lifecycle']['tasks'][i]
                op = case['issued'][i]
                names.append(op['name'])
                _need(events[event]==dict(kind='configure',task=op['name']) and
                      events[event+1]==dict(kind='issue',task=op['name']), 'issue')
                for reg,args in op['fields'].items():
                    operand = next((d for d in op['descriptors'] if d['register']==reg),None)
                    pos = operand['index'] if operand else None
                    logical = 'TR9' if op['kind']=='load' and pos==1 else reg
                    remap = logical != reg
                    _need(not remap or reg=='TR'+str(extra), 'non-owner')
                    bid = op['bindings'][pos] if operand else None
                    role = (('dst','lhs','rhs') if op['kind']=='add' else ('src','dst'))[pos] if operand else 'mode'
                    history = by_reg[reg]
                    _need(not history or history[-1]['marker'] < event, 'live configuration')
                    key = [reg,len(history)+1]
                    row = rows[len(keys)]
                    expected = dict(key=key, previous=history[-1]['key'] if history else None,
                        task=t['name'], iteration=t['iteration'], origin=t['origin'], source=i,
                        role=role, operand=pos, direction=op['kind'], logical=logical,
                        register_class='CFG' if not operand else ('TR' if operand['space']=='LMEM' else 'GR'),
                        allocation='synthetic_pool' if remap else 'fixed_emitter',
                        payload=args, binding=bid, version=s['rebound_plan']['allocations'][bid]['version']
                        if operand else None, config=event, reader=event+1, marker=marker,
                        real=dict.fromkeys(GAPS, 'UNKNOWN'))
                    _need(wire_equal({k:v for k,v in row.items() if k not in ('boundary','next_write')},
                                     expected), 'physical definition')
                    history.append(row)
                    keys.append(key)
                    changed.append(key)
                event += 2
            boundaries.append(dict(marker=event, prefix=names[:], releases=changed))
            event += 1
        _need(event==len(events) and len(keys)==len(rows) and wire_equal(keys, ledger['real_pending'])
              and wire_equal(boundaries, ledger['synthetic_group_end']), 'return coverage')
        for history in by_reg.values():
            for j,d in enumerate(history):
                later = j+1 < len(history)
                _need(wire_equal([d['next_write'],d['boundary']],
                                 [history[j+1]['config'],'across_unbound_wait'] if later else [None,'exit']),
                      'successor')
        return dict(status='MATCHED', generations=len(keys), real='UNKNOWN')
    except (KeyError, AttributeError, IndexError, TypeError, ValueError, LookupError, RecursionError) as exc:
        return dict(status='INVALID', reason=str(exc))


def delayed(ledger, key, *, weak):
    """Single-register projection with every other right returned at its marker.

    One trace only. The frozen definition remains live even if its issuing
    task has completed. No task-wide FREE bit is interpreted as a register.
    """
    _need(type(weak) is bool and any(wire_equal(d['key'], key) and d['allocation']=='synthetic_pool'
                                  for d in ledger['generations']), 'unknown generation')
    live, path = {}, []
    def end(status, reason, event):
        return dict(status=status, reason=reason, at=event, pending=list(live.values()),
                    path=path, key=key, identity=ledger['identity'], exhaustive=False)
    for wait in ledger['synthetic_group_end']:
        releases = wait['releases']
        for index, pair in enumerate(releases):
            d, = (r for r in ledger['generations'] if r['key']==pair)
            if pair[0] in live:
                return end('INVALID','live_rewrite',d['config'])
            live[pair[0]] = pair
            path.append(['define',d['config'],pair])
            if index+1 == len(releases) or not any(
                    r['key']==releases[index+1] and r['config']==d['config']
                    for r in ledger['generations']):
                path.append(['issue',d['reader']])
        for reg,pair in list(live.items()):
            if pair != key:
                path.append(['release',wait['marker'],pair])
                del live[reg]
        if live and not weak:
            return end('BLOCKED','leave_wait',wait['marker'])
        path.append(['leave_wait',wait['marker']])
    return end('INVALID','live_exit',None) if live else end('UNKNOWN','delay_not_observed',None)


def scope_diagnostic(expected, observation):
    """Reject contradictory test observations. No caller can prove ownership."""
    try:
        if not isinstance(observation,dict) or set(observation)-{
                'module','worker','object','lifetime','definition','implicit_alias','held','initialization'}:
            return 'INVALID'
        for k in ('module','worker','object','lifetime','definition'):
            if observation.get(k) is not None and not wire_equal(expected[k], observation[k]):
                return 'INVALID'
        for k in ('implicit_alias','held'):
            if observation.get(k) is not None and observation[k] is not False:
                return 'INVALID'
        return 'UNKNOWN'
    except (KeyError, TypeError):
        return 'INVALID'
