# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Finite counter-period checks, separate from model wait admission.

The trace interface is an explicit synthetic test language. It cannot establish
an SDK entry condition. The real diagnostic consumes the existing source/C
checks and records the unresolved entry seed; no caller-supplied runtime facts
or successful trace can instantiate the model provider.
"""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from .rv_contracts import digest, unknown_contract
from .rv_mapping_types import wire_equal

RULE = 'rv-counter-period-v1'
U32 = (1 << 32) - 1
MAX_STEPS = 128


def u32(value):
    if type(value) is not int or not 0 <= value <= U32:
        raise ValueError('not an unsigned 32-bit counter')
    return value


def threshold_branch(bd, gdma, sampled):
    """The issue-entry threshold is compared for equality AFTER submission."""
    values = [None if x is None else u32(x) for x in (bd, gdma, sampled)]
    b, g, t = values
    if t is not None and (b == t or g == t):
        return True
    if None in values:
        return None
    return False


def check_trace(trace):
    """Replay concrete finite transitions, never trust period/covers/verdicts.

Issue, enqueue, data completion, and reset control completion are distinct.
There is no completion scheduler here: the input specifies one interleaving.
Other interleavings and unknown entry values are not enumerated implicitly.
The reset success trace requires explicit control publication. Numeric equality
alone can return before a zero-setting control executes; it is not an SDK
acknowledgement and cannot justify a new coherent period here.
"""
    errors, unknown, rows = [], [], []
    f = [None, None]; done = [None, None]
    pending = [[], []]; completed = []; submitted = []; commands = {}
    active = None; need_reset = False; reset_stage = None; snapshot = None
    control_enqueued = set(); control_done = set(); generation = 0
    previous = []; last_wait = False
    try:
        if set(trace) != {'domain', 'identity', 'initial', 'steps'} or trace['domain'] != 'synthetic_test':
            raise ValueError('trace is synthetic only; declarations are not entry evidence')
        identity = trace['identity']
        if set(identity) != {'worker', 'F', 'F_lifetime', 'core', 'engines', 'ports', 'engine_lifetimes'}:
            raise ValueError('complete object and lifetime identity required')
        if any(len(identity[k]) != 2 for k in ('engines', 'ports', 'engine_lifetimes')):
            raise ValueError('two selected engine identities required')
        if (any(not isinstance(identity[k], str) or not identity[k] for k in ('worker', 'F', 'F_lifetime'))
                or any(not isinstance(identity[k], list) for k in ('engines', 'ports', 'engine_lifetimes'))
                or any(not isinstance(v, str) or not v for k in ('engines', 'engine_lifetimes') for v in identity[k])
                or len(set(identity['engines'])) != 2):
            raise ValueError('distinct selected engine objects and explicit lifetime identities required')
        u32(identity['core'])
        for port in identity['ports']: u32(port)
        init = trace['initial']
        if set(init) != {'F', 'completion', 'pending'}:
            raise ValueError('initial state schema')
        for dst, key in ((f, 'F'), (done, 'completion')):
            if type(init[key]) is not list or len(init[key]) != 2: raise ValueError('counter pair')
            dst[:] = [None if x is None else u32(x) for x in init[key]]
        if init['pending'] is None:
            unknown.append('initial producer prefix not established')
        elif init['pending'] != []:
            errors.append('old commands are outside the declared initial completion base')
        for a, b in zip(f, done):
            if a is None or b is None: unknown.append('initial target/completion base unknown')
            elif a != b: errors.append('initial submission and completion bases differ')
        if not isinstance(trace['steps'], list) or not 1 <= len(trace['steps']) <= MAX_STEPS:
            raise ValueError('finite transition budget')

        def expect(step, key, value):
            if key in step and not wire_equal(step[key], value):
                errors.append('incorrect ' + key)

        def check_wait(targets):
            # A numeric comparison is necessary, never sufficient for coverage.
            if any(pending) or any(not c['enqueued'] for c in commands.values()):
                errors.append('wait returned with uncovered or delayed commands')
            for d, t in zip(done, targets):
                if d is None or t is None: unknown.append('wait target/completion unknown')
                elif d < t: errors.append('unsigned wait target not reached')

        for ordinal, step in enumerate(trace['steps']):
            if not isinstance(step, dict):
                raise ValueError('transition must be a mapping')
            if not wire_equal(step.get('identity'), identity):
                errors.append('object/core/port/lifetime mismatch')
            if 'task' in step and (type(step['task']) is not str or not step['task']):
                raise ValueError('task identity must be a string')
            op = step.get('op'); last_wait = False
            allowed = {'op', 'identity'}
            if op == 'issue_begin':
                allowed |= {'task', 'threshold'}
                if active or need_reset or reset_stage: raise ValueError('issue before prior issue/reset returned')
                task = step['task']
                if task in submitted: raise ValueError('duplicate task')
                t = step['threshold']
                if t is not None: u32(t)
                else: unknown.append('issue-entry threshold unknown')
                active = {'task': task, 'threshold': t, 'snapshot': list(f), 'incremented': False,
                          'enqueued': False}
                submitted.append(task)
            elif op == 'increment':
                allowed |= {'F', 'snapshot'}
                if not active or active['incremented']: raise ValueError('increment phase')
                if f[1] == U32: unknown.append('counter wrap invalidates monotone prefix proof')
                f[1] = None if f[1] is None else (f[1] + 1) & U32
                active['snapshot'][1] = f[1]
                active['incremented'] = True
                commands[active['task']] = {'generation': generation, 'enqueued': False}
                expect(step, 'F', f); expect(step, 'snapshot', active['snapshot'])
            elif op == 'enqueue':
                allowed |= {'task'}
                if not active or not active['incremented'] or active['enqueued'] or step['task'] != active['task']:
                    raise ValueError('enqueue is not the current incremented command')
                pending[1].append(step['task']); active['enqueued'] = True
                commands[step['task']]['enqueued'] = True
            elif op == 'complete_data':
                allowed |= {'task', 'completion'}
                task = step['task']
                if not pending[1] or pending[1][0] != task: raise ValueError('completion is not selected queue head')
                if commands[task]['generation'] != generation: raise ValueError('old command completed in new cycle')
                pending[1].pop(0); completed.append(task)
                done[1] = None if done[1] is None else (done[1] + 1) & U32
                expect(step, 'completion', done)
            elif op == 'issue_end':
                allowed |= {'reset_taken'}
                if not active or not active['incremented']: raise ValueError('issue end phase')
                if not active['enqueued']: errors.append('increment/stored is not actual enqueue')
                branch = threshold_branch(f[0], f[1], active['threshold'])
                expect(step, 'reset_taken', branch)
                if branch is None: unknown.append('post-submit equality branch unresolved')
                need_reset = branch is True
                snapshot = list(active['snapshot']); active = None
            elif op == 'wait':
                allowed |= {'targets', 'covers'}
                if active or need_reset or reset_stage: raise ValueError('body wait before issue/reset return')
                expect(step, 'targets', f); expect(step, 'covers', submitted)
                check_wait(f)
                if any(x not in completed for x in submitted): errors.append('numeric wait lacks actual prefix coverage')
                rows.append({'step': ordinal, 'targets': list(f), 'generation': generation,
                             'previously_completed': list(previous), 'new_tasks': submitted[len(previous):]})
                previous = list(submitted); last_wait = True
            elif op == 'reset_drain':
                allowed |= {'targets'}
                if not need_reset or reset_stage: raise ValueError('reset without equality branch')
                expect(step, 'targets', snapshot); check_wait(snapshot)
                reset_stage = 'drained'
            elif op == 'reset_clear':
                if reset_stage != 'drained': raise ValueError('reset clear before complete drain')
                # SDK clears snapshot and F storage, NOT engine completion here.
                snapshot = [0, 0]; f[:] = [0, 0]; reset_stage = 'cleared'
            elif op == 'control_enqueue':
                allowed |= {'engine', 'snapshot_during', 'snapshot_after'}
                engine = u32(step['engine'])
                if reset_stage != 'cleared' or engine != len(control_enqueued) or engine not in (0, 1):
                    raise ValueError('reset control order')
                during = list(snapshot); during[engine] += 1
                expect(step, 'snapshot_during', during)
                # Both generators restore the requested zero in the snapshot.
                snapshot[engine] = 0; expect(step, 'snapshot_after', snapshot)
                control_enqueued.add(engine)
            elif op == 'complete_control':
                allowed |= {'engine', 'completion'}
                engine = u32(step['engine'])
                if engine not in control_enqueued or engine in control_done: raise ValueError('control not pending')
                done[engine] = 0; control_done.add(engine)
                expect(step, 'completion', done)
            elif op == 'reset_equal_return':
                allowed |= {'targets'}
                # This checks the claimed period relation, not merely whether
                # the SDK's numeric equality loop could return.
                if reset_stage != 'cleared' or control_done != {0, 1}:
                    raise ValueError('new cycle before both reset controls complete')
                expect(step, 'targets', snapshot)
                if done != snapshot: errors.append('reset equality target mismatch')
                generation += 1; reset_stage = None; need_reset = False
                control_done.clear(); control_enqueued.clear()
            elif op == 'unknown_writer':
                unknown.append('unresolved writer can change targets, threshold or producer set')
            else:
                errors.append('unsupported transition: ' + str(op))
            if set(step) - allowed:
                errors.append('unrecognized transition fields (no period/proven overrides)')
        if active or need_reset or reset_stage or any(pending) or not last_wait:
            errors.append('incomplete issue/reset/exit coverage')
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        errors.append(str(exc))
    return {'status': 'INVALID' if errors else 'UNKNOWN' if unknown else 'VALID_UNDER_CONTRACT',
            'violations': errors, 'unknown': sorted(set(unknown)), 'waits': rows,
            'final_F': f, 'final_completion': done, 'reset_transitions': generation,
            'rule': RULE, 'input_digest': digest(trace), 'domain': 'synthetic_test',
            'runtime_entry_proved': False, 'execution_allowed': False}


def source_basis():
    names = ('rv_counter_period.py', 'rv_wait_binding.py', 'rv_wait_binding_check.py',
             'rv_model_binding.py', 'rv_plan_verify.py', 'rv_shadow_schedule_check.py')
    return {n: sha256((Path(__file__).parent / n).read_bytes()).hexdigest() for n in names}


def entry_facts():
    """Fixed reviewed transcription, not caller assertions or an admission."""
    return {
            'historical_host': 'prior model harness is an entry-family reference, not execution of this Shadow',
            'worker_core_F_engine': 'UNKNOWN at the first Copy after launch barrier and kernel-start branch',
            'threshold_template': 0, 'configure_core_0_to_3_AP0_threshold': 0x3ffff,
            'current_issue_threshold': 'UNKNOWN: template/configure is not a writer-closure proof',
            'initial_F_completion_and_pending': 'UNKNOWN: individual zero constructors do not establish one live period',
            'reset_equality_targets': [0, 0],
            'reset_target_scope': 'normal preserved generators: temporary increments then requested zero; controls must finish',
            'reset_equality_limit': 'numeric equality is not control completion acknowledgement'}


def _observation_constraints(wait_result):
    """Check local input constraints; full original-source checks remain M25's.

    Saved replay must also run check_binding against the original analysis,
    request and Shadow, not trust its stored verdict. No routine here upgrades
    those inputs or establishes runtime entry facts.
    """
    from .rv_copy_contracts import copy_subset
    o = wait_result['real_observation']
    p, c, ctx = (o[k] for k in ('program', 'contract', 'context'))
    copy_subset(p)
    if (ctx.get('domain') != 'real' or not wire_equal(ctx['scope'], p['scope'])
            or not wire_equal(ctx['resources']['scope'], p['scope'])
            or ctx['resources']['program_digest'] != digest(p)
            or not wire_equal(c, unknown_contract(p['scope'], sorted({t['operation'] for t in p['tasks']})))
            or wait_result['rule']['instantiated_rights'] != []
            or not wire_equal(wait_result['rule']['scope'], p['scope'])):
        raise ValueError('uninstantiated real-source period observation required')
    if digest(wait_result['live_after_address']) != wait_result['live_allocated_facts']['IR_digest']:
        raise ValueError('live IR identity changed')


def diagnose_period(wait_result, reference_source):
    """Real-source entry diagnostic; accepts no purported runtime state table."""
    from .rv_wait_binding_check import prefixes, check_c
    out = {'rule': RULE, 'status': 'UNKNOWN', 'coherent_period': 'UNKNOWN',
           'source_basis': source_basis(), 'instantiated_rights': [],
           'execution_allowed': False, 'violations': [], 'waits': []}
    try:
        o = wait_result['real_observation']; p, q = o['program'], o['plan']
        _observation_constraints(wait_result)
        # Independent C and prefix checks, not the saved verdict or native log alone.
        c = check_c(wait_result['bound_analysis']['lifecycle'],
                    {'source': wait_result['bound_source'],
                     'events': wait_result['bound_analysis']['emission_events'], 'format': 'rv-copy-add-C-v1'},
                    wait_result['live_allocated_facts']['source_tasks'], q,
                    reference_source, wait_result['rule'])
        prefix = prefixes(p, q)
        if c['status'] == 'INVALID' or prefix['status'] == 'INVALID':
            raise ValueError('actual C/prefix relation invalid')
        tasks = {t['name']: t for t in p['tasks']}
        issued = [e['task'] for e in q['events'] if e['kind'] == 'issue']
        directions = [tuple(a['space'] for a in tasks[n]['accesses']) for n in issued]
        if (directions != [('GMEM', 'LMEM')]*2 + [('LMEM', 'GMEM')]*2 or
                [w['after_issues'] for w in prefix['waits']] != [2, 4]):
            out['scope'] = 'OUTSIDE_FIXED_N2'; return out
        out['scope'] = 'FIRST_N2_ENTRY_NOT_INSTANTIATED'
        out['inputs'] = digest([o, wait_result['live_allocated_facts'], wait_result['bound_source'],
                                wait_result['rule'], wait_result['source_identity']])
        out['entry_relation'] = entry_facts()
        out['issue_relations'] = [
            {'task': n, 'ordinal': i, 'snapshot': ['B0', 'u32(G0+%d)' % i],
             'post_submit_reset_predicate': 'u32(G0+%d)==T%d OR B0==T%d' % (i, i, i),
             'condition': 'same objects, no earlier reset/wrap, complete normal enqueue prefix'}
            for i, n in enumerate(issued, 1)]
        for w in prefix['waits']:
            out['waits'].append({**deepcopy(w), 'target_pair_if_no_reset': ['B0', 'G0+'+str(w['after_issues'])],
                                 'completion_base': 'UNKNOWN', 'coherent_period': 'UNKNOWN'})
        out['wrapper'] = {'separate': True, 'SDK_calls': 1, 'new_Copy_tasks': [],
                          'period': 'UNKNOWN; does not establish the preceding body waits'}
        out['remaining'] = ['first_Copy_F_and_engine_seed', 'launch_prefix_producer_and_writer_closure',
                            'per_issue_threshold_preservation', 'normal_reset_control_enqueue_and_publication']
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        out['status'] = 'INVALID'; out['violations'].append(str(exc))
    return deepcopy(out)


def check_diagnostic(wait_result, reference_source, report):
    """Validate a saved report without invoking its diagnostic producer."""
    from .rv_wait_binding_check import prefixes, check_c
    bad = []
    try:
        o = wait_result['real_observation']; p, q = o['program'], o['plan']
        _observation_constraints(wait_result)
        prefix = prefixes(p, q)
        actual = check_c(wait_result['bound_analysis']['lifecycle'],
                         {'source': wait_result['bound_source'], 'events': wait_result['bound_analysis']['emission_events'], 'format': 'rv-copy-add-C-v1'},
                         wait_result['live_allocated_facts']['source_tasks'], q, reference_source, wait_result['rule'])
        if actual['status'] == 'INVALID': bad.extend(actual['violations'])
        if prefix['status'] == 'INVALID': bad.extend(prefix['violations'])
        if report.get('scope') != 'FIRST_N2_ENTRY_NOT_INSTANTIATED' or not wire_equal(report.get('entry_relation'), entry_facts()): bad.append('entry provenance altered')
        if report['rule'] != RULE or report['source_basis'] != source_basis(): bad.append('stale rule/source')
        expected = digest([o, wait_result['live_allocated_facts'], wait_result['bound_source'],
                           wait_result['rule'], wait_result['source_identity']])
        if report.get('inputs') != expected: bad.append('stale program/IR/C/entry binding')
        if report['status'] != 'UNKNOWN' or report['coherent_period'] != 'UNKNOWN': bad.append('unproved entry upgrade')
        if report['instantiated_rights'] != [] or report['execution_allowed'] is not False: bad.append('period diagnostic cannot grant rights')
        if (type(report['waits']) is not list or type(report['issue_relations']) is not list
                or report['violations'] != []):
            raise ValueError('invalid diagnostic lists')
        if len(report['waits']) != len(prefix['waits']): bad.append('wait omission')
        for w, a in zip(report['waits'], prefix['waits']):
            if not isinstance(w, dict) or set(w) != set(a) | {'target_pair_if_no_reset','coherent_period','completion_base'}:
                raise ValueError('invalid period wait shape')
            if any(not wire_equal(w.get(k), v) for k, v in a.items()): bad.append('wrong actual prefix/period')
            if w.get('target_pair_if_no_reset') != ['B0', 'G0+'+str(a['after_issues'])]: bad.append('wrong target relation')
            if w.get('coherent_period') != 'UNKNOWN' or w.get('completion_base') != 'UNKNOWN': bad.append('invented seed')
        issued = [e['task'] for e in q['events'] if e['kind'] == 'issue']
        tasks = {t['name']: t for t in p['tasks']}
        if ([tuple(a['space'] for a in tasks[n]['accesses']) for n in issued]
                != [('GMEM', 'LMEM')]*2 + [('LMEM', 'GMEM')]*2
                or [w['after_issues'] for w in prefix['waits']] != [2, 4]):
            bad.append('not the fixed N2 prefix')
        if any(not isinstance(r, dict) or set(r) != {'task','ordinal','snapshot','post_submit_reset_predicate','condition'}
               for r in report['issue_relations']):
            raise ValueError('invalid issue relation shape')
        if [r['task'] for r in report['issue_relations']] != issued: bad.append('issue/source mismatch')
        for i, r in enumerate(report['issue_relations'], 1):
            if not wire_equal(r['ordinal'], i) or r['snapshot'] != ['B0', 'u32(G0+%d)' % i]: bad.append('snapshot mismatch')
            if r['post_submit_reset_predicate'] != 'u32(G0+%d)==T%d OR B0==T%d' % (i, i, i): bad.append('equality/threshold mismatch')
            if r.get('condition') != 'same objects, no earlier reset/wrap, complete normal enqueue prefix':
                bad.append('conditional target formula lost its premises')
        if report['remaining'] != ['first_Copy_F_and_engine_seed', 'launch_prefix_producer_and_writer_closure',
                                    'per_issue_threshold_preservation', 'normal_reset_control_enqueue_and_publication'] or not wire_equal(report['wrapper'], {'separate': True, 'SDK_calls': 1, 'new_Copy_tasks': [],
                'period': 'UNKNOWN; does not establish the preceding body waits'}): bad.append('missing entry/exit boundary')
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc: bad.append(str(exc))
    return {'status': 'INVALID' if bad else 'UNKNOWN', 'structure': 'MISMATCH' if bad else 'MATCHED',
            'violations': bad, 'execution_allowed': False,
            'inputs': digest([{k:v for k,v in (wait_result if isinstance(wait_result, dict) else {}).items() if k != 'counter_period'},
                              {k:v for k,v in (report if isinstance(report, dict) else {}).items() if k != 'independent_check'}])}
