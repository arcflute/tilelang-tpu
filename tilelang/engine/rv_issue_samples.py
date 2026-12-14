# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Read-only mixed issue points. Synthetic samples never identify a live worker."""
from copy import deepcopy

from .rv_contracts import digest
from .rv_mapping_types import wire_equal

VERSION = 'synthetic-execution-study-v1'
MODES = ('current', 'history', 'fixed', 'group_entry', 'resample', 'unknown')
SUBJECT = ('module', 'worker', 'core', 'tls', 'object', 'lifetime', 'epoch')
WRITERS = ('initialization_or_poll', 'control_update', 'snapshot_refresh',
           'prior_wait_effect', 'callback_or_reentry', 'counter_reset')
GAPS = dict(current=['same_epoch', 'accepted_prefix', 'stable_selector'],
            snapshot=['same_epoch', 'committed_sample', 'generation', 'stable_selector'],
            history=['same_epoch', 'initial_tables', 'layout_and_access_history'])


def validate(options):
    if (type(options) is not dict or set(options) != {'version', 'mode', 'policy', 'max_end'}
            or options['version'] != VERSION or options['mode'] not in MODES
            or options['policy'] not in ('dependency', 'geometry')
            or (options['max_end'] is not None and
                (type(options['max_end']) is not int or not 0 < options['max_end'] < 2**32))):
        raise ValueError('explicit bounded synthetic execution study required')


def transition(before, after, threshold, changes):
    """Check a claimed local DMA step in a synthetic writer test, not a real trace.

    A completed refresh samples both counters after the step. A changed
    selector alone cannot justify a new generation. Unknown writes stop flow.
    """
    from .rv_counter_period import u32, threshold_branch
    try:
        missing = False
        allowed = set(SUBJECT) | {'pair', 'accepted', 'mode', 'sample'}
        for x in (before, after):
            if type(x) is not dict or set(x)-allowed:
                return 'INVALID'
            for k in SUBJECT:
                if x.get(k) is None:
                    missing = True
                elif k in ('core', 'worker', 'lifetime', 'epoch'):
                    u32(x[k])
                elif type(x[k]) is not str or not x[k]:
                    return 'INVALID'
            if x.get('mode') is None:
                missing = True
            elif x['mode'] not in GAPS:
                return 'INVALID'
            if x.get('pair') is None:
                missing = True
            elif type(x['pair']) is not list or len(x['pair']) != 2:
                return 'INVALID'
            else:
                for value in x['pair']:
                    u32(value)
            if 'accepted' in x and type(x['accepted']) is not bool:
                return 'INVALID'
            if x.get('mode') == 'snapshot' or (x is before and 'refresh' in changes and x.get('sample') is not None):
                s = x.get('sample')
                if s is None:
                    missing = True
                elif (type(s) is not dict or set(s) != {'generation', 'pair', 'origin'}
                      or type(s['pair']) is not list or len(s['pair']) != 2
                      or type(s['origin']) is not str or not s['origin']):
                    return 'INVALID'
                else:
                    u32(s['generation'])
                    for v in s['pair']:
                        u32(v)
        if any(before.get(k) is not None and after.get(k) is not None
               and not wire_equal(before[k], after[k]) for k in SUBJECT):
            return 'INVALID'
        if (type(changes) is not list or any(w not in
                ('refresh', 'disable', 'enable_history', 'incomplete_refresh', 'unknown_writer',
                 'marker', 'reset', 'wide_store', 'tls_rebind') for w in changes)):
            return 'INVALID'
        if threshold is not None:
            u32(threshold)
        if (missing or not before.get('accepted') or threshold is None or
                set(changes)-{'refresh', 'disable', 'enable_history'}):
            return 'UNKNOWN'
        bd, dma = before['pair']
        if dma == 2**32-1 or threshold_branch(bd, dma+1, threshold):
            return 'UNKNOWN'
        if after['pair'] != [bd, dma+1]:
            return 'INVALID'
        mode, sample = before['mode'], before.get('sample')
        for event in changes:
            if event == 'enable_history':
                mode = 'history'
            elif mode != 'history':
                if event == 'disable':
                    mode = 'current'
                else:
                    if sample is None:
                        return 'UNKNOWN'
                    sample = dict(generation=sample['generation']+1, pair=after['pair'],
                                  origin='after_issue')
                    mode = 'snapshot'
        if mode != after['mode'] or (mode == 'snapshot' and not wire_equal(sample,after['sample'])):
            return 'INVALID'
        return 'CONDITIONAL'
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, RecursionError):
        return 'INVALID'


def _scope(real, spec, s, cfg, ledger):
    return dict(version=VERSION, domain='synthetic_test', real_mode='UNKNOWN',
                real_subject=dict.fromkeys(SUBJECT), required=deepcopy(GAPS),
                target=deepcopy(real['lifecycle']['scope']), cpu=deepcopy(s['source_identity']),
                layout=digest(s['schedule_after_address']), text=digest(s['schedule_source']),
                plan=digest(spec['plan']), rebound=digest(s['rebound_plan']),
                subject=digest([ledger, cfg, real['allocation_use_index']]),
                execution_allowed=False, SDK_wait_binding='UNBOUND')


def collect(real, spec, receipt, cfg):
    """Retain actual events separately from counterfactual sampling instants."""
    s, ledger = receipt['shadow'], receipt['physical']
    head = _scope(real, spec, s, cfg, ledger)
    rows = []
    for rank, field in enumerate(receipt['dependency']['issues']):
        g = field['group']
        defs = [d for d in ledger['generations'] if d['task'] == field['task']]
        first = not rank or rows[-1]['group'] != g
        row = dict(rank=rank, source=field['source'], task=field['task'], group=g,
                   registers=[d['key'] for d in defs], configure=defs[0]['config'],
                   issue=defs[0]['reader'], marker=defs[0]['marker'],
                   local_writers=list(WRITERS), possible=list(GAPS),
                   before=field['before'], after=field['after'], side=field['engine'],
                   fixed=dict(pair=[10,34], generation=0, origin='prior'),
                   group_entry=dict(pair=field['before'] if first else rows[-1]['before'],
                                    generation=g+1, origin='group_entry'),
                   resample=dict(pair=field['before'], generation=rank+1,
                                 origin='group_entry' if first else 'after_issue'))
        rows.append(row)
    return deepcopy(dict(head, samples=rows))


def check(real, spec, receipt, cfg, observed):
    """Reconstruct issue order from allocated IR, marker positions and verified C."""
    from .rv_dependency_trace import check as check_fields
    try:
        s, ledger = receipt['shadow'], receipt['physical']
        if check_fields(real,spec,s,cfg,ledger,receipt['dependency']) != 'MATCHED':
            return 'INVALID'
        head = _scope(real, spec, s, cfg, ledger)
        if not wire_equal(head, {k:v for k,v in observed.items() if k != 'samples'}):
            return 'INVALID'
        facts = s['allocated_facts']
        order = facts['source_tasks']
        orig = [t['name'] for t in real['lifecycle']['tasks']]
        counters = [12,37]
        seen = 0
        if not isinstance(observed['samples'],list) or len(order) != len(observed['samples']):
            return 'INVALID'
        for g,wait in enumerate(s['C_check']['waits']):
            initial = counters[:]
            for j in range(seen,wait['after_nodes']):
                task = order[j]
                side = int(facts['operations'][j]['operation'] != 'tl.tpu.add')
                event = 2*j+g
                before = counters[:]
                counters[side] += 1
                expected = dict(rank=j, source=orig.index(task), task=task, group=g,
                    registers=[d['key'] for d in ledger['generations'] if d['config']==event],
                    configure=event, issue=event+1, marker=wait['event_id'],
                    local_writers=list(WRITERS), possible=list(GAPS),
                    before=before, after=counters, side=side,
                    fixed={'generation':0,'origin':'prior','pair':[10,34]},
                    group_entry={'generation':g+1,'origin':'group_entry','pair':initial},
                    resample={'generation':j+1,'origin':'group_entry' if j==seen else 'after_issue',
                              'pair':before})
                if not wire_equal(observed['samples'][j],expected):
                    return 'INVALID'
            seen = wait['after_nodes']
        return 'MATCHED' if seen == len(order) else 'INVALID'
    except (ValueError, KeyError, AttributeError, TypeError, IndexError, RecursionError):
        return 'INVALID'


# Conditional write sets for one normally returning DMA and its successor.
# A callback with an unknown target cannot be assumed to preserve any live field.
STATE = ('subject', 'epoch', 'selector', 'instruction_bit', 'active', 'current',
         'snapshot', 'history', 'command', 'accepted', 'threshold', 'published')
WRITES = {
    'configure': (), 'lane_mask': (), 'saturate': (), 'round': (),
    'wide_control': ('selector', 'instruction_bit'),
    'wide_metadata': ('active',), 'foreign_issue': ('current', 'history', 'published'),
    'borrowed_command': ('command', 'accepted'),
    'sync_reset': ('current', 'epoch', 'published'),
    'command_reset': ('current', 'snapshot', 'history', 'epoch', 'published'),
    'marker': STATE, 'callback': STATE, 'reentry': STATE,
}


def residue(before, after, threshold, effects):
    """Conditional single-writer observation of the resident pair, even when idle.

    A complete effect list for one live subject is a synthetic premise. This
    proves neither unobservability of stale bytes nor any transfer of rights.
    """
    result = propagate(before, after, threshold, effects, _resident=True)
    return dict(result, version='rv-resident-pair-v1', unobservable='UNKNOWN',
                execution_allowed=False)


def propagate(before, after, threshold, effects, *, _resident=False):
    """Check one conditional DMA increment, then ordered possible writes.

    A known subject mismatch contradicts this same-subject claim. A possible
    write kills only the fields it reaches. In particular an unknown selector
    does not license a different counter or a replacement command.
    """
    from .rv_counter_period import threshold_branch
    lost, first = set(), {}
    changes = ('disable', 'refresh', 'enable_history')

    def result(status, reason):
        return dict(status=status, reason=reason, affected=sorted(lost),
                    first_loss=first, real='UNKNOWN')

    def kill(fields, index, writer):
        for field in fields:
            first.setdefault(field, [index, writer])
            lost.add(field)

    try:
        if type(effects) is not list or len(effects) > 128 or any(
                type(x) is not str or x not in (*changes, 'incomplete_refresh', *WRITES)
                for x in effects):
            return result('INVALID', 'effect')
        # Request structural/identity validation only. Do not check equations
        # for the deterministic subsequence with unknown effects removed.
        if transition(before, after, threshold, ['unknown_writer'] +
                      [x for x in effects if x in changes]) == 'INVALID':
            return result('INVALID', 'shape_or_subject')
        if _resident:
            for point in (before, after):
                sample = point.get('sample')
                if sample is not None and transition(
                        dict(point, mode='snapshot'), point, threshold, ['unknown_writer']) == 'INVALID':
                    return result('INVALID', 'malformed_resident_sample')
        if any(x.get(k) is None for k in SUBJECT for x in (before, after)):
            kill(STATE if _resident else ['subject'], -1, 'missing_identity')
        if not before.get('accepted') or after.get('accepted') is False:
            kill(['accepted', 'command', 'published'], -1, 'unconfirmed_accept')
        pair = before.get('pair')
        if pair is None or threshold is None:
            kill(WRITES['command_reset'], -1, 'unknown_reset')
        else:
            tiu, dma = pair
            if dma == 2**32-1 or threshold_branch(tiu, dma+1, threshold):
                kill(WRITES['command_reset'], -1, 'wrap' if dma == 2**32-1 else 'threshold')
            pair = [tiu, dma+1]

        mode = before.get('mode')
        selector = None if mode is None else mode != 'history'
        active = mode == 'snapshot' if selector else None
        sample = before.get('sample')
        refreshed = False
        fresh_pair = None
        uncommitted = None
        if mode is None:
            kill(['selector', 'active'], -1, 'missing_mode')
        for i, effect in enumerate(effects):
            if effect in WRITES:
                kill(WRITES[effect], i, effect)
                if 'snapshot' in WRITES[effect]:
                    refreshed = False
                    uncommitted = None
            elif effect == 'enable_history':
                selector = False
                lost.discard('selector')
            elif effect == 'incomplete_refresh':
                # This event explicitly stops before the store. The previous
                # generation can still be present, but no new one is committed.
                if 'snapshot' not in lost:
                    uncommitted = sample
                refreshed = False
                kill(['snapshot', 'active'], i, effect)
            elif 'selector' in lost:
                if effect == 'refresh':
                    uncommitted = None
                    refreshed = False
                kill(['active'] if effect == 'disable' else ['active', 'snapshot'], i, effect)
            elif selector:
                active = effect == 'refresh'
                lost.discard('active')
                if active:
                    # Even an unknown prior generation cannot put stale
                    # counter values into a known successful refresh.
                    uncommitted = None
                    refreshed = True
                    fresh_pair = None if 'current' in lost else pair
                    if ('snapshot' in lost or 'current' in lost or sample is None
                            or sample['generation'] == 2**32-1):
                        kill(['snapshot'], i, 'unknown_origin')
                    else:
                        sample = dict(pair=pair, generation=sample['generation']+1, origin='after_issue')

        if after.get('pair') is None:
            kill(['current'], len(effects), 'missing_pair')
        elif 'current' not in lost and not wire_equal(after['pair'], pair):
            return result('INVALID', 'counter_without_writer')
        mode = after.get('mode')
        required = {'subject', 'epoch', 'selector', 'current', 'command', 'accepted'}
        if mode is None:
            kill(['selector'], len(effects), 'missing_mode')
        elif 'selector' not in lost and selector != (mode != 'history'):
            return result('INVALID', 'selector_without_writer')
        elif mode == 'history':
            required.add('history')
        else:
            required.add('active')
            if active is None:
                kill(['active'], len(effects), 'unknown_activity')
            if 'active' not in lost and active != (mode == 'snapshot'):
                return result('INVALID', 'activity_without_writer')
        if mode == 'snapshot' or _resident:
            required.add('snapshot')
            observed = after.get('sample')
            if uncommitted is not None and observed is not None and not wire_equal(
                    uncommitted, observed):
                return result('INVALID', 'generation_without_commit')
            if refreshed and observed is not None and (
                    observed['origin']!='after_issue' or
                    (fresh_pair is not None and not wire_equal(observed['pair'],fresh_pair))):
                return result('INVALID', 'inconsistent_refresh')
            if sample is None or observed is None:
                kill(['snapshot'], len(effects), 'missing_sample')
            elif 'snapshot' not in lost and not wire_equal(sample, after['sample']):
                return result('INVALID', 'snapshot_without_writer')
        if required & lost:
            return result('UNKNOWN', 'missing_or_clobbered')
        return result('CONDITIONAL', 'preserved_under_hypotheses')
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
        return result('INVALID', 'malformed')


def interval_report(receipt):
    """Attach conditional paths to already audited samples, not real permissions."""
    windows = []
    points = receipt['sampling']
    rows = points['samples']
    for i, (a, b) in enumerate(zip(rows, rows[1:])):
        if a['group'] != b['group']:
            continue
        windows.append(dict(prior=rows[i-1]['marker'] if i else None,
            events=[a['configure'], a['issue'], b['configure'], b['issue'], b['marker']],
            sources=[a['source'], b['source']], generations=[a['registers'], b['registers']],
            domain='synthetic_test', before=a['before'], if_accepted=b['before'],
            current_target=b['before'][1-b['side']], stable_target=a['group_entry']['pair'][1-b['side']],
            real_mode='UNKNOWN', real_entry='UNKNOWN'))
    return deepcopy(dict(version='issue-intervals-v1', points=digest(points), windows=windows,
                         required_identity=list(SUBJECT), losses={k:list(v) for k,v in WRITES.items()},
                         checker=['disabled', 'success', 'abort'], storer=['bound_disjoint', 'unknown_target'],
                         guards=['drained_prefix', 'same_subject', 'normal_copy', 'preserved_command',
                                 'exclusive_writers', 'no_reset', 'same_completion_period'],
                         execution_allowed=False))
