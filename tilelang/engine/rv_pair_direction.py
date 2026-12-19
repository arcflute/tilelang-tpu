# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Compiler-only factorial comparison on a single prepared role pair."""
from copy import deepcopy

from .rv_contracts import digest
from .rv_native_facts import need
from .rv_order_check import CLOSED
from .rv_pair_direction_check import VERSION, examine, validate_request


def _emit(target, mod, image, table, calls, header, rows):
    import tvm
    from .rv_order import _observe
    fn = tvm._ffi.get_global_func('target.describe.tilelang_rv_pair_direction_v1')
    return _observe(fn(mod, target, image, *(tvm.runtime.convert(x) for x in
                                            (table, calls, header, rows))))


def _instructions(entry, groups, reverse, scoped):
    """Ranks in the assignment are immutable. Waits close groups, not ranks."""
    rows = deepcopy(entry['instructions'])
    issued = []
    event = 0
    for group in groups:
        pair = len(group) == 2
        start = len(issued)
        issued.extend(reversed(group) if pair and reverse else group)
        event += 2 * len(group) + (2 if pair and scoped else 0)
        for index, task in enumerate(group, start):
            row = rows[index]
            need(row['source'] == str(task), 'assignment sequence')
            end = index == len(issued) - 1
            row.update(issue_rank=str(issued.index(task)), wait=str(event) if end else '-',
                       prefix=','.join(map(str, issued)) if end else '')
        event += 1
    return rows


def _dependencies(trial, reverse):
    from .rv_dependency_trace import analyze
    from .rv_execution_edges import _trajectory

    case = deepcopy(trial['staged']['case'])
    if reverse:
        pair, = (g for g in case['groups'] if len(g) == 2)
        pair.reverse()
    rows = analyze(trial['shadow'], trial['physical'], case)['issues']
    samples = []
    for rank, row in enumerate(rows):
        g = row['group']
        if not rank or rows[rank-1]['group'] != g:
            entry = row['before']
        samples.append(dict(issue=rank, source=row['source'], side=row['engine'], group=g,
                            before=row['before'], after=row['after'],
                            group_entry=dict(pair=entry, generation=g+1, origin='group_entry')))
    modes = {}
    for mode in ('current', 'group_entry', 'history', 'unknown'):
        fields, edges = _trajectory(mode, samples, rows)
        modes[mode] = dict(fields=fields, edges=None if mode == 'unknown' else edges)
    return dict(issues=rows, scenarios=modes, actual='UNKNOWN')


def _choices(tables):
    def edge(label, mode):
        edges = tables[label]['scenarios'][mode]['edges']
        return None if edges is None else edges[0] if edges else []

    # Conditional illustrations only. No assumption about scope activation.
    return {k: recommend(edge('forward', a), edge('reverse', b)) for k, a, b in (
        ('both_current', 'current', 'current'), ('both_history', 'history', 'history'),
        ('both_entry', 'group_entry', 'group_entry'), ('actual', 'unknown', 'unknown'),
        ('only_add_current', 'current', 'group_entry'),
        ('only_load_current', 'group_entry', 'current'))}


def describe_matrix(target, mod, base, *roots):
    """Reuse the exact v1 controls. Never materialize an executable module."""
    import tvm
    from .rv_shadow_schedule import source_calls
    from .rv_shadow_schedule_check import read_schedule

    out = dict(CLOSED, version=VERSION, SAFE_TO_RUN=False)
    try:
        _, spec, cfg, anchor, order, _ = roots
        validate_request(cfg)
        if len(spec['program']['tasks']) != 8 or base['status'] == 'UNSUPPORTED':
            return dict(out, status='UNSUPPORTED', reason='requires the N2 first pair')
        if base['status'] == 'BOUNDED':
            raise TimeoutError('first pair bounded')
        need(base['status'] == 'OBSERVED' and base['root'] == digest(roots),
             'missing independent controls')
        key = digest([roots, base['binding']])
        trial = anchor['trial']
        shadow = trial['shadow']
        image = shadow['schedule_after_address']
        need(tvm.ir.save_json(mod) == image, 'changed assignment')
        facts = read_schedule(mod, shadow['reference_facts'], spec['program'], shadow['rebound_plan'])
        calls = source_calls(mod, facts, spec['program'])
        entry = order['G_pre']
        tables = {name: _dependencies(trial, name == 'reverse') for name in ('forward', 'reverse')}
        comparison = dict(tables=tables, choices=_choices(tables))
        units = {}
        for reverse, scoped in ((True, False), (False, True), (True, True)):
            label = 'G_pre' + ('_rev' if reverse else '') + ('_par' if scoped else '')
            header = dict(entry['header'], version=VERSION, variant=label)
            rows = _instructions(entry, trial['staged']['case']['groups'], reverse, scoped)
            native = _emit(target, mod, image, deepcopy(shadow['native_descriptor']),
                           calls, deepcopy(header), deepcopy(rows))
            need(tvm.ir.save_json(mod) == image, 'changed native input')
            raw = dict(header=header, instructions=rows, native=native)
            units[label] = dict(raw, check=examine(roots, label, raw))
        from .rv_pair_direction_check import check_dependencies
        check_dependencies(trial, base, units, comparison)
        need(key == digest([roots, base['binding']]), 'changed roots')
        return dict(out, status='OBSERVED', root=key, units=units, comparison=comparison,
                    binding=digest([key, units, comparison]))
    except Exception as exc:
        return dict(out, status='BOUNDED' if isinstance(exc, TimeoutError) else 'INVALID',
                    reason=type(exc).__name__ + ': ' + str(exc)[:240])


def recommend(forward, reverse, *, exhaustive=True):
    """Synthetic read prerequisites only. Reversing a serial edge is a tie."""
    result = dict(direction='original', execution_allowed=False)
    if exhaustive is not True:
        return dict(result, reason='BOUNDED')
    if forward is None or reverse is None:
        return dict(result, reason='UNKNOWN')
    need(all(type(edge) is list and len(edge) in (0, 2)
             and all(type(i) is int and 0 <= i < 8 for i in edge)
             and len(edge) == len(set(edge)) for edge in (forward, reverse)), 'edge')
    need(not forward or not reverse or forward == reverse[::-1], 'unrelated pair')
    change = bool(forward and not reverse)
    return dict(direction='reverse' if change else 'original', execution_allowed=False,
                removed=[forward] if forward else [], added=[reverse] if reverse else [],
                reason='fewer read constraints' if change else 'no reduction')
