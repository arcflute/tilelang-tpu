# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent reader for an N2 matrix. No emission, linking or loading."""
from . import rv_first_pair_check as controls
from .rv_contracts import digest
from .rv_mapping_types import wire_equal
from .rv_native_facts import need
from .rv_order_check import CLOSED

VERSION = 'rv-pair-direction-v1'
DIRECTIONS = {'G_pre_rev': (True, False), 'G_pre_par': (False, True),
              'G_pre_rev_par': (True, True)}


def validate_request(cfg):
    controls.validate_request(cfg)
    request = dict(version=VERSION, domain='synthetic_test', target='cmodel', purpose='ET_REL_ONLY',
                   add_issue_preserves_dma=True, no_async_config_writers=True,
                   scope_preserves_configuration=True, both_directions_progress=True)
    need(wire_equal(cfg['direction_study'], request) and 'subset_study' not in cfg
         and 'snapshot_study' not in cfg, 'expected an isolated synthetic direction study')


def _source_pair(shadow, original):
    ops = shadow['storage_reference']['original_facts']['operations']
    (load, add), = (g for g in original['groups'] if len(g) == 2)
    first, second = ops[load], ops[add]
    li, = first['iterations']
    ai, = second['iterations']
    need(len(ops) == 8 and li['extent'] == ai['extent'] == 2 and li['path'] == ai['path']
         and li['ordinal'] == ai['ordinal'] + 1 and first['operation'] == 'tl.tpu.copy'
         and second['operation'] == 'tl.tpu.add' and first['accesses'][0]['space'] == 'GMEM'
         and all(a['dtype'] == 'float16' and a['shape'] == (
             [4, 64] if a['space'] == 'GMEM' else [4, 32]) for op in ops for a in op['accesses']),
         'not an adjacent-iteration N2 pair')
    owner = first['accesses'][1]['instance']
    consumers = [(op, a['operand']) for op in ops for a in op['accesses']
                 if a['space'] == 'LMEM' and a['mode'] == 1 and a['instance'] == owner]
    (consumer, operand), = consumers
    need(consumer['operation'] == second['operation'] and consumer['iterations'] == [li]
         and operand == 1 and first['accesses'][1]['owner'] == second['accesses'][1]['owner'],
         'wrong next input role')
    return [load, add]


def examine(roots, label, raw):
    from .rv_execution_check import reference
    from .rv_mixed_completion import decode, directional
    from .rv_order_text_check import _inspect

    real, spec, cfg, anchor, order, identity = roots
    validate_request(cfg)
    reverse, scoped = DIRECTIONS[label]
    trial = anchor['trial']
    shadow = trial['shadow']
    need(order['control'] == anchor['control'] == 'NOT_REQUESTED'
         and trial['staged']['status'] == 'VALID_UNDER_CONTRACT'
         and wire_equal(shadow['source_identity'], identity)
         and anchor['export']['allocated_ir'] == shadow['schedule_after_address'],
         'wrong direction origin')
    original = decode(real, spec, shadow, cfg)
    need(wire_equal(original, trial['staged']['case']), 'changed preconditions')
    source = _source_pair(shadow, original)
    case, ledger = _inspect(shadow, original, raw['header'], raw['instructions'], raw['native'],
                            test_guard=controls.OBJECT, direction=(reverse, scoped))
    pair, = (g for g in case['groups'] if len(g) == 2)
    baseline = order['G_pre']['ledger']
    by_id = lambda flow: sorted(flow['values'], key=lambda v: v['source'])
    need(pair == (source[::-1] if reverse else source) and ledger['peak'] == 2
         and ledger['waits'] == baseline['waits'] and ledger['wrapper'] == 1
         and wire_equal(by_id(ledger['flow']), by_id(baseline['flow'])),
         'changed ordered operands, addresses, consumers or values')
    stages = {}
    for name, edges, boundary in [('free', [], 'read'), ('before_reads', [pair], 'read'),
                                  ('publish_only', [pair], 'publish')]:
        run = directional(case, edges, boundary, parallel=scoped)
        if run['status'] == 'BOUNDED':
            raise TimeoutError(run['reason'])
        need(run['status'] == 'VALID_UNDER_CONTRACT' and run['exhaustive']
             and not run['deadlock'] and run['distinct_outputs'] == 1
             and run['atomic']['status'] == 'ATOMIC_FULL_DRAIN_ONLY'
             and bool(run['witnesses']) == bool(edges), 'incomplete direction proof')
        other = reference(case, edges, boundary, run['witnesses'], prepare=True, parallel=scoped)
        need(wire_equal(other, {k: run[k] for k in other}), 'independent phase mismatch')
        stages[name] = run
    reads = ['GMEM'] if reverse else ['left', 'right']
    return dict(ledger=ledger, stages=stages, gate=dict(publisher=pair[0], reader=pair[1],
                inputs=reads), assignment=digest(shadow['schedule_after_address']),
                purpose='ET_REL_ONLY', wait='STATIC_CALL_SHAPE_MATCH', scope_effect='UNKNOWN')


def check_dependencies(trial, base, units, comparison):
    """Derive samples from the actual issue traces. Do not sample on open/close."""
    from .rv_dependency_trace import _check_rows
    from .rv_execution_check import _verify_fields

    shadow = trial['shadow']
    facts = shadow['allocated_facts']
    by_name = dict(zip(facts['source_tasks'], facts['operations']))
    case = trial['staged']['case']
    tables = comparison['tables']
    need(set(tables) == {'forward', 'reverse'}, 'directions')
    pair, = (g for g in case['groups'] if len(g) == 2)
    for name, plain, scoped in [('forward', base['units']['G_pre'], units['G_pre_par']),
                                ('reverse', units['G_pre_rev'], units['G_pre_rev_par'])]:
        groups = plain['check']['ledger']['groups']
        need(wire_equal(groups, scoped['check']['ledger']['groups']), 'scope reordered issues')
        names = [case['source'][i]['name'] for group in groups for i in group]
        ops = [by_name[n] for n in names]
        projected = dict(operations=ops, source_tasks=names)
        table = tables[name]
        rows = table['issues']
        _check_rows(shadow, projected, dict(case, groups=groups), rows)
        samples = []
        for g, members in enumerate(groups):
            entry = rows[len(samples)]['before']
            for i in members:
                row = rows[len(samples)]
                samples.append(dict(issue=len(samples), source=i, side=row['engine'],
                                    before=row['before'], after=row['after'],
                                    group_entry=dict(pair=entry, generation=g+1, origin='group_entry')))
        local = dict(shadow=dict(allocated_facts=projected), sampling=dict(samples=samples),
                     dependency=dict(issues=rows), staged=dict(case=dict(groups=groups)))
        expected = {}
        for mode in ('current', 'group_entry', 'history', 'unknown'):
            scenario = table['scenarios'][mode]
            edges = _verify_fields(mode, local, scenario)
            need(wire_equal(edges, [pair if name == 'forward' else pair[::-1]]
                            if mode == 'current' else []), 'wrong directional constraint')
            expected[mode] = dict(fields=scenario['fields'], edges=None if mode == 'unknown' else edges)
        need(wire_equal(table, dict(issues=rows, scenarios=expected, actual='UNKNOWN')),
             'unbound execution evidence')
    # Under the synthetic N2 counter model only a current second command
    # adds an unsatisfied prerequisite. Validate the selection independently.
    stable = dict(direction='original', execution_allowed=False)
    choices = dict(actual=dict(stable, reason='UNKNOWN'))
    for key in ('both_entry', 'both_current', 'both_history', 'only_add_current', 'only_load_current'):
        left = key in ('both_current', 'only_add_current')
        right = key in ('both_current', 'only_load_current')
        choices[key] = dict(execution_allowed=False, removed=[pair] if left else [],
                            added=[pair[::-1]] if right else [], direction='original',
                            reason='no reduction')
        if left and not right:
            choices[key].update(direction='reverse', reason='fewer read constraints')
    need(wire_equal(comparison, dict(tables=tables, choices=choices)), 'direction selection')


def audit(roots, base, observed):
    controls.audit(roots, base)
    units = {}
    for label in DIRECTIONS:
        entry = observed['units'][label]
        raw = {k: entry[k] for k in ('header', 'instructions', 'native')}
        units[label] = dict(raw, check=examine(roots, label, raw))
    comparison = observed['comparison']
    check_dependencies(roots[3]['trial'], base, units, comparison)
    key = digest([roots, base['binding']])
    need(wire_equal(observed, dict(CLOSED, version=VERSION, SAFE_TO_RUN=False,
                                  status='OBSERVED', root=key, units=units,
                                  comparison=comparison, binding=digest([key, units, comparison]))), 'wrong matrix receipt')
