# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Split existing P0 groups after placement, without changing any issue rank."""
from copy import deepcopy
from functools import lru_cache
from itertools import product

from .rv_contracts import digest
from .rv_native_facts import need
from .rv_order_check import CLOSED
from .rv_pair_subset_check import VERSION, validate


def select(classes, allowance):
    """Best suffix for each remaining number of spare descriptor acquisitions."""
    @lru_cache(None)
    def best(i, remaining):
        if i == len(classes):
            return 0, 0, ''
        free, cost, bits = best(i+1, remaining)
        split = (free, cost, '0'+bits)
        if not remaining or classes[i] not in 'FB':
            return split
        free, cost, bits = best(i+1, remaining-1)
        return max(split, (free + int(classes[i] == 'F'), cost-1, '1'+bits))
    return best(0, allowance)[2]


def _choose(policy):
    letters, reasons = '', []
    for site in policy['sites']:
        checks = (site['disjoint_state'], site['progress'], site['late_write_safe'])
        if False in checks:
            kind, why = 'X', 'conflict'
        elif None in checks or site['edge'] == 'unknown':
            kind, why = 'U', 'missing premise'
        elif site['edge'] == 'read':
            kind, why = 'B', 'publication before both reads'
        else:
            kind, why = 'F', 'no additional gate'
        letters += kind
        reasons.append(why)
    limit = policy['uses'] if policy['credits'] == 2 else 0
    bits = select(letters, limit)
    return dict(classes=letters, reasons=reasons, mask=bits,
                missed_free=letters.count('F')-bits.count('1'))


def _material(original, mask):
    case = deepcopy(original)
    groups, prefixes, prior = [], [], []
    choice = iter(mask)
    for group in original['groups']:
        if len(group) == 2 and next(choice) == '0':
            load = case['issued'][group[0]]
            dest = load['descriptors'][1]
            args = load['fields'].pop(dest['register'])
            args[0] = '9'
            load['fields']['TR9'] = args
            dest.update(register='TR9', descriptor_args=args[:])
            groups.extend([[task] for task in group])
        else:
            groups.append(group[:])
    for group in groups:
        prior.extend(group)
        prefixes.append(prior[:])
    case.update(groups=groups, prefixes=prefixes, credits=max(map(len, groups)))
    return case


def _instructions(trial, mask, commands, case):
    shadow = trial['shadow']
    route = ''.join(''.join(str(s[2])+',' for s in r['slots'])+';' for r in commands)
    config = [r for r in shadow['native_descriptor'] if r['kind'] == 'configure']
    uses = mask.count('1')
    header = dict(version=VERSION, variant='late_subset', pool=config[0]['pool'],
                  mask=mask, uses=str(uses), credits=str(case['credits']), route=route,
                  lifetime='none' if not uses else 'once' if uses == 1 else 'per_group')
    prefix, rows = [], []
    event = generation = 0
    for group in case['groups']:
        paired = len(group) == 2
        generation += int(paired)
        for i in group:
            rank = len(rows)
            op = case['issued'][i]
            tr = op['descriptors'][1]['descriptor_args'][0] if op['kind'] == 'load' else '0'
            event += 2
            prefix.append(str(i))
            end = i == group[-1]
            rows.append(dict(rank=str(rank), source=str(i), tr=tr, span=config[rank]['span'],
                             generation=str(generation if paired else 0),
                             step='single' if not paired else 'join' if end else 'late',
                             wait=str(event) if end else '-', prefix=','.join(prefix) if end else ''))
            event += int(end)
    return header, rows


def _emit(mod, target, image, table, calls, header, rows):
    import tvm
    from .rv_order import _observe
    native = tvm._ffi.get_global_func('target.describe.tilelang_rv_pair_subset_v1')
    return _observe(native(mod, target, image, *(tvm.runtime.convert(x) for x in
                                                (table, calls, header, rows))))


def _run(case, edges):
    from .rv_mixed_completion import gated
    r = gated(case, edges, 'read')
    if r['status'] == 'BOUNDED':
        raise TimeoutError(r['reason'])
    need(r['status'] == 'VALID_UNDER_CONTRACT' and r['atomic']['status'] == 'ATOMIC_FULL_DRAIN_ONLY'
         and r['terminals'] and r['exhaustive'] and not r['deadlock']
         and r['distinct_outputs'] == 1, 'unsafe group boundary')
    return {k: r[k] for k in ('states', 'transitions', 'first_publishers', 'completion_orders',
                              'distinct_outputs', 'cut_sizes', 'deadlock', 'exhaustive',
                              'edges', 'boundary', 'witnesses')}


def produce(mod, target, spec, cfg, anchor, root):
    import tvm
    from .rv_shadow_schedule import source_calls
    from .rv_shadow_schedule_check import read_schedule
    validate(cfg)
    study = cfg['subset_study']
    if study['domain'] == 'actual':
        return dict(CLOSED, version=VERSION, status='UNKNOWN', domain='actual',
                    reason='unbound wait and descriptor ownership')
    trial = anchor['trial']
    shadow = trial['shadow']
    orig = trial['staged']['case']
    pairs = [g for g in orig['groups'] if len(g) == 2]
    n = len(pairs)
    if n > 4:
        raise TimeoutError('more than four original pairs')
    need(n and all(len(p['sites']) == n for p in study['policies']), 'site count')
    if len(orig['issued']) != sum(t['kind'] == 'add' for t in orig['issued'])*4:
        return dict(CLOSED, version=VERSION, status='UNSUPPORTED', reason='outside binary tile scope')
    image = shadow['schedule_after_address']
    need(tvm.ir.save_json(mod) == image, 'assignment changed')
    facts = read_schedule(mod, shadow['reference_facts'], spec['program'], shadow['rebound_plan'])
    calls = source_calls(mod, facts, spec['program'])
    auto = [_choose(p) for p in study['policies']]
    masks = {'0'*n, *(p['mask'] for p in auto)}
    if study['frontier']:
        masks.update(map(''.join, product('01', repeat=n)))
    units = {}
    for mask in sorted(masks):
        case = _material(orig, mask)
        header, rows = _instructions(trial, mask, anchor['prefix']['commands'], case)
        native = _emit(mod, target, image, deepcopy(shadow['native_descriptor']), calls,
                       deepcopy(header), deepcopy(rows))
        need(tvm.ir.save_json(mod) == image, 'mutated physical module')
        runs = {'free': _run(case, [])}
        if study['frontier'] and '1' in mask:
            runs['blocked'] = _run(case, [g for g in case['groups'] if len(g) == 2])
        units[mask] = dict(header=header, instructions=rows, native=native, runs=runs)
    return dict(CLOSED, version=VERSION, status='OBSERVED', root=root, pairs=pairs,
                automatic=auto, units=units, binding=digest([root, auto, units]))
