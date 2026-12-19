# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Opt-in Copy/Add experiment. Reuse the proposal state, verifier and Shadow.

Neither the search order nor the comparison key is a performance model.
No executable artifact, real capability or permission is constructed here.
"""
from collections import Counter
from copy import copy, deepcopy

from .rv_async_proposals import (_Builder, _Blocked, _Stop, async_synthetic_projection,
                                 propose_async_plans)
from .rv_contracts import check_contract, digest, fact
from .rv_lifecycle import original_plan
from .rv_resources import bounds, original_capacity
from .rv_validation_boundary import validation_goal


def _options(options):
    defaults = {'width': 6, 'attempts': 4096, 'predict': True, 'placement_budget': None,
                'staged': False, 'adaptive': False, 'class_limits': None, 'prefer_load': False}
    if isinstance(options, dict) and 'descriptor_pool' in options:
        defaults['descriptor_pool'] = None
        if 'address_study' in options:
            from .rv_address_feedback import validate, TAIL_VERSION, PRUNED_VERSION
            validate(options['address_study'])
            if options['address_study']['version'] in (TAIL_VERSION, PRUNED_VERSION) and (
                    type(options.get('execution_study')) is not dict or
                    options['execution_study'].get('max_end') != options['address_study']['max_end']):
                raise ValueError('shortlist must use the execution study limit')
            defaults['address_study'] = None
            if 'execution_study' in options:
                from . import rv_issue_samples as samples
                samples.validate(options['execution_study'])
                if options['address_study']['mode'] != 'unknown':
                    raise ValueError('keep the reference placement neutral')
                defaults['execution_study'] = None
                if 'prefix_study' in options:
                    from .rv_mixed_prefix_check import VERSION
                    if options['prefix_study'] != VERSION:
                        raise ValueError('unknown mixed prefix request')
                    defaults['prefix_study'] = None
                if 'order_study' in options:
                    from .rv_order_check import validate
                    validate(options)
                    defaults.update(order_study=None, load_reference=None, role_study=None)
                    if 'subset_study' in options:
                        from .rv_pair_subset_check import validate as validate_subset
                        validate_subset(options)
                        defaults['subset_study'] = None
                    if 'pcie_pair_study' in options:
                        from .rv_pcie_pair_check import validate_request
                        validate_request(options)
                        defaults['pcie_pair_study'] = None
                    if 'late_model_study' in options:
                        from .rv_late_model_check import validate_request
                        validate_request(options)
                        defaults['late_model_study'] = None
                    if 'first_pair_study' in options:
                        from .rv_first_pair_check import validate_request
                        validate_request(options)
                        defaults['first_pair_study'] = None
                        if 'direction_study' in options:
                            from .rv_pair_direction_check import validate_request
                            validate_request(options)
                            defaults['direction_study'] = None
                    if 'layout_study' in options:
                        from .rv_order_layout_check import VERSION as layout_version
                        from .rv_order_check import DESCRIPTOR_VERSION, ET_REL_VERSION, MODEL_UNIT_VERSION
                        if (options['layout_study'] != layout_version
                                or options['order_study']['version'] not in (
                                    DESCRIPTOR_VERSION, ET_REL_VERSION, MODEL_UNIT_VERSION)):
                            raise ValueError('invalid serial layout request')
                        defaults['layout_study'] = None
                if 'snapshot_study' in options:
                    from .rv_snapshot_check import validate
                    validate(options['snapshot_study'])
                    defaults['snapshot_study'] = None
                    if 'scope_text' in options:
                        from .rv_scope_text_check import VERSION
                        if options['scope_text'] != VERSION or 'prefix_study' not in options:
                            raise ValueError('V3 requires mixed prefix and scope requests')
                        defaults['scope_text'] = None
                        if 'load_reference' in options:
                            from .rv_load_reference_check import VERSION
                            if options['load_reference'] != VERSION:
                                raise ValueError('invalid load reference')
                            defaults['load_reference'] = None
                            if 'role_study' in options:
                                from .rv_role_layout_check import validate as validate_roles
                                validate_roles(options['role_study'])
                                model = options['snapshot_study']
                                if model['plans']>128 or model['actions']>16:
                                    raise ValueError('reserve half the control budget per layout')
                                defaults['role_study'] = None
    if (not isinstance(options, dict) or set(options) - set(defaults) !=
            {'scenario', 'budget', 'credits', 'reserved'}):
        raise ValueError('explicit synthetic scenario and resource bounds required')
    cfg = {**defaults, **deepcopy(options)}
    if cfg['scenario'] not in ('P0', 'P1', 'P2') or type(cfg['predict']) is not bool:
        raise ValueError('unknown synthetic scenario or prediction mode')
    for key, limit in [('width', 12), ('attempts', 4096), ('credits', 2), ('budget', 2**31-1)]:
        if type(cfg[key]) is not int or not 1 <= cfg[key] <= limit:
            raise ValueError('invalid limit: ' + key)
    if any(type(cfg[k]) is not bool for k in ('staged','adaptive','prefer_load')):
        raise ValueError('expected Boolean experiment flags')
    if 'descriptor_pool' in cfg:
        from .rv_descriptor_check import spare
        spare(cfg['descriptor_pool'])
        if cfg['scenario'] != 'P0' or cfg['width'] > 6:
            raise ValueError('descriptor experiment requires held configurations and bounded width')
        cfg['staged'] = True
    if cfg['class_limits'] is not None:
        from .rv_mapping_types import wire_equal
        if cfg['credits'] != 2 or not wire_equal(cfg['class_limits'],
                {'tensor_dma':1,'tensor_arithmetic':1}):
            raise ValueError('expected explicit synthetic one-per-class limits with total two')
    if cfg['adaptive'] or cfg['prefer_load'] or cfg['class_limits'] is not None:
        cfg['staged'] = True
    if cfg['placement_budget'] is None:
        cfg['placement_budget'] = cfg['budget']
    if type(cfg['placement_budget']) is not int or not 0 < cfg['placement_budget'] <= cfg['budget']:
        raise ValueError('placement may only tighten budget')
    return cfg


def project(real, cfg):
    """Only project missing SDK effects, never erase unknown source semantics."""
    capacity, inconsistent = original_capacity(real)
    if inconsistent or not capacity or cfg['budget'] > capacity:
        raise ValueError('missing or inconsistent original capacity')
    if not 1 <= len(real['tasks']) <= 32:
        raise ValueError('bounded task limit')
    if not any(t['operation'] == 'tl.tpu.add' for t in real['tasks']):
        raise ValueError('mixed preview requires arithmetic')
    for t in real['tasks']:
        modes = {'tl.tpu.copy': [1,2], 'tl.tpu.add': [2,1,1]}.get(t['operation'])
        src = t['source']
        if (not modes or [a['mode'] for a in t['accesses']] != modes or t['unknown']
                or src.get('execution_condition') != 'finite_unconditional'
                or src.get('implicit_scratch') != 'none_emitted_for_supported_Copy_Add; SDK internals UNKNOWN'
                or any(a['may_alias'] or not a['region'] for a in t['accesses'])):
            raise ValueError('ambiguous operands, control or scratch')
    p, c, ctx = async_synthetic_projection(
        real, capacity=capacity, budget=cfg['budget'], outstanding=cfg['credits'],
        wait_coverage='all_prior_tasks', capture_at_issue=cfg['scenario'] == 'P2')
    if cfg['scenario'] == 'P1':
        field = fact(['state:GR32', 'state:TR8', 'state:TR9'], 'SYNTHETIC',
                     ['DMA descriptors read on issue return in this projected source only'])
        field['source'] = [digest(real), digest(p['scope']), 'tl.tpu.copy']
        c['facts']['configuration_read_complete_on_issue_return'] = field
        p['projection']['assumptions'].append(field['evidence'][0])
    assumptions = p['projection']['assumptions']
    assumptions.remove('no reserved regions in the synthetic address space')
    assumptions.append('synthetic excluded intervals per lane: ' + str(cfg['reserved']))
    ctx['resources']['reserved_per_lane'] = fact(cfg['reserved'], 'SYNTHETIC', ['explicit exclusions'])
    if cfg.get('class_limits') is not None:
        ctx['resources']['class_outstanding'] = dict(cfg['class_limits'])
        assumptions.append('synthetic one outstanding command per resource class')
    if 'descriptor_pool' in cfg:
        p['projection']['descriptor_pool'] = deepcopy(cfg['descriptor_pool'])
        ctx['descriptor_pool'] = deepcopy(cfg['descriptor_pool'])
        assumptions.append('synthetic only: at most one additional load destination TR until wait')
    ctx['resources']['program_digest'] = digest(p)
    resource, errors, gaps = bounds(p, ctx)
    bad, unknown = check_contract(c, ctx)
    if errors or gaps or bad or unknown or p['obligations']:
        raise ValueError('unverified inputs: ' + str(errors + gaps + bad + unknown + p['obligations']))
    if any(end > capacity for _, end in resource['reserved']):
        raise ValueError('reservation outside original capacity')
    return p, c, ctx


def _fork(builder):
    # Source graph, contract, immutable appended entries and geometry are read-only.
    child = copy(builder)
    child.rights = {n: dict(s) for n,s in builder.rights.items()}
    child.leases = list(builder.leases)
    child.order = list(builder.order)
    child.decisions = list(builder.decisions)
    child.q = {**builder.q, 'events': list(builder.q['events']),
               'allocations': dict(builder.q['allocations']), 'bindings': dict(builder.q['bindings'])}
    # fit() computes fresh slots, locations and remaining-consumer sets.
    return child


def _groups(tasks, events):
    groups, current, prefix = [], [], []
    for e in events:
        if e['kind'] == 'issue':
            current.append(e['task'])
            prefix.append(e['task'])
        elif e['kind'] == 'wait':
            classes = Counter(tasks[n]['resource'] for n in current)
            mixed = set(classes) == {'tensor_dma', 'tensor_arithmetic'}
            iterations = {tuple(map(tuple, tasks[n]['iteration'])) for n in current}
            groups.append({'tasks': current, 'covers': list(prefix), 'peak': dict(classes),
                           'mixed': mixed, 'cross': mixed and len(iterations) > 1})
            current = []
    return groups, current


def _reservation(b):
    return sum(b.families[f]['bytes_per_lane'] for f, _ in set(b.locations.values()))


def _store_first(tasks, group):
    return int(len(group)==2 and all(tasks[n]['resource']=='tensor_dma' for n in group)
               and any(a['space']=='GMEM' and a['mode']==2 for a in tasks[group[0]]['accesses']))


def _priority(b, prefer_load=False):
    groups, tail = _groups(b.tasks, b.q['events'])
    cross = sum(g['cross'] for g in groups)
    # Reward a full group in progress, and don't prefer a forced singleton
    # simply because it has not yet consumed a wait event.
    if len(tail) == 2:
        left, right = (b.tasks[n] for n in tail)
        cross += left['iteration'] != right['iteration'] and left['resource'] != right['resource']
    indices = tuple(b.names.index(n) for n in b.order)
    versions = tuple(b.q['allocations'][a]['version'] for n in b.order for a in b.q['bindings'][n])
    penalty = sum(_store_first(b.tasks, g['tasks']) for g in groups) + _store_first(b.tasks, tail) if prefer_load else 0
    return len(groups), -cross, sum(indices), _reservation(b), penalty, indices, versions


def beam(p, c, ctx, cfg):
    resource, errors, gaps = bounds(p, ctx)
    if errors or gaps:
        raise ValueError('unbound search resources')
    root = _Builder(p, original_plan(p), c, resource, 'mixed_beam', cfg['attempts'], validation_goal(ctx))
    # Keep external writes in source order even for disjoint regions.
    last = None
    for n,t in root.tasks.items():
        if any(a['space'] == 'GMEM' and a['mode'] & 2 for a in t['accesses']):
            if last is not None:
                root.pred[n].add(last)
            last = n
    frontier, rejected = [root], Counter()
    stats = {'attempts': 0, 'layers': [], 'pruned': 0, 'limited': False,
             'rejections': rejected, 'complete': 0}
    descriptor_mode = 'descriptor_pool' in cfg
    reg = None
    if descriptor_mode:
        from .rv_descriptor_check import spare
        reg = spare(cfg['descriptor_pool'])
        stats.update(configuration_checks=0, configuration_limit=4096, rebinding_trials=0)
    adaptive = cfg.get('adaptive', False)
    if adaptive:
        stats.update(expansion=[], screened=0)
    for depth in range(len(root.names)):
        successors = []
        left = len(root.names) - depth
        start = stats['attempts']
        # Upper bound for one continuation: <= 2 group choices x 2 slots
        # per unissued operation. Spend surplus on additional frontier states.
        reserve = 2 * left * (left - 1)
        width = len(frontier)
        if adaptive:
            width = min(width, max(1, (cfg['attempts']-start-reserve)//(4*left)))
            stats['pruned'] += len(frontier)-width
            stats['expansion'].append(dict(depth=depth, width=width, start=start, reserve=reserve))
        for b in frontier[:width]:
            opened = [n for n in b.order if not b.fully_reusable(n)]
            choices = [b] if len(opened) < min(2, cfg['credits']) else []
            if opened:
                closed = _fork(b)
                closed.wait(opened, [{'reason':'beam_group_boundary'}])
                choices.append(closed)
            for state in choices:
                for n,t in state.tasks.items():
                    if n in state.rights or not state.pred[n] <= state.rights.keys():
                        continue
                    local_write = any(a['space'] == 'LMEM' and a['mode'] == 2 for a in t['accesses'])
                    if adaptive:
                        # A missing visibility predecessor cannot be repaired by
                        # either slot choice. Count the eliminated alternatives.
                        if any('device' not in state.rights.get(v[0],{}).get('visible',())
                               for i in range(len(t['accesses']))
                               if (v := state.reads.get((n,i))) is not None):
                            stats['screened'] += resource['versions'] if local_write else 1
                            continue
                    for k in range(resource['versions'] if local_write else 1):
                        if adaptive and local_write and cfg['predict']:
                            obj = next(a['storage'] for a in t['accesses'] if a['mode']==2)
                            family = state.object_family[obj]
                            if ((family,k) not in state.locations.values()
                                and _reservation(state)+state.families[family]['bytes_per_lane']
                                    > cfg['placement_budget']):
                                stats['screened'] += 1
                                rejected['predicted_reservation'] += 1
                                continue
                        if stats['attempts'] >= cfg['attempts']:
                            stats['limited'] = True
                            return [], stats
                        stats['attempts'] += 1
                        # Look one task back inside the still-open group. No
                        # additional branch: the fixed pair would collide, and
                        # there is at most one spare. Closing the group remains
                        # an independent, charged alternative.
                        rename = None
                        if descriptor_mode:
                            stats['configuration_checks'] += 1
                            if reg and state is b and len(opened) == 1 and t['operation'] == 'tl.tpu.add':
                                prev = state.tasks[opened[0]]
                                if (prev['operation'] == 'tl.tpu.copy' and
                                        [a['space'] for a in prev['accesses']] == ['GMEM','LMEM']):
                                    rename = (opened[0], reg)
                                    stats['rebinding_trials'] += 1
                        try:
                            fit = state.fit(n, write_slot=k, load_destination=rename)
                        except _Blocked as exc:
                            rejected[exc.reason] += 1
                            continue
                        child = _fork(state)
                        if rename:
                            child.q['load_tr'] = {**child.q.get('load_tr', {}), rename[0]: reg}
                        child.issue(n, fit)
                        if cfg['predict'] and _reservation(child) > cfg['placement_budget']:
                            rejected['predicted_reservation'] += 1
                            continue
                        successors.append(child)
        if not successors:
            break
        # Heuristic diversity, never a claim of future-state equivalence.
        # Round-robin across source orders before retaining alternative slots.
        buckets = {}
        for b in sorted(successors, key=lambda b:_priority(b, cfg.get('prefer_load',False))):
            key = tuple(e.get('task') for e in b.q['events'] if e['kind'] != 'configure')
            buckets.setdefault(key, []).append(b)
        frontier = [group[i] for i in range(max(map(len, buckets.values())))
                    for group in buckets.values() if i < len(group)][:cfg['width']]
        stats['pruned'] += len(successors) - len(frontier)
        stats['layers'].append([depth+1, len(successors), len(frontier)])
    plans = []
    for b in frontier:
        if len(b.order) == len(root.names):
            b.wait([n for n in b.order if not b.fully_reusable(n)], [{'reason': 'final_drain'}])
            plans.append(deepcopy(b.q))
    stats['complete'] = len(plans)
    return plans, stats


def _candidate_sets(p, c, ctx, cfg):
    """Keep M21's three-entry wire format. The bounded beam is a separate pool."""
    preview = propose_async_plans(p, c, ctx)
    extra, stats = beam(p, c, ctx, cfg)
    inputs = [digest(x) for x in (p,c,ctx)]
    pools = [preview['candidates'], []]
    for i,q in enumerate(extra):
        pools[1].append({'index':i,'plan':q,'strategy':'mixed_beam',
                         'binding':digest([inputs,i,'mixed_beam',q])})
    return pools, stats, preview['stopped']


def _rank(m):
    return (m['waits'], -m['cross'], m['reserved'], m['active'], m['order'], m['versions'])


def compare(p, c, ctx, cfg, pools):
    from .rv_mapping_types import wire_equal
    r, bad, gaps = bounds(p,ctx)
    if bad or gaps or not wire_equal([r.get('class_outstanding'), r['outstanding'],
                                    r['budget'],r['reserved']],
                                   [cfg.get('class_limits'),cfg['credits'],cfg['budget'],cfg['reserved']]):
        raise ValueError('resource selection scope mismatch')
    from .rv_backend_mapping import describe_mapping
    from .rv_mapping_verify import check_mapping
    from .rv_mapping_types import mapping_rules
    from .rv_evidence import collect_evidence
    from .rv_plan_verify import verify_plan
    from .rv_mixed_check import metrics, VALID
    from .rv_shadow_schedule_check import check_events
    from .rv_mapping_types import wire_equal
    if not wire_equal(cfg.get('descriptor_pool'), ctx.get('descriptor_pool')):
        raise ValueError('descriptor selection scope changed')
    evidence = collect_evidence(p,c,ctx)
    rules = mapping_rules('synthetic','all_prior_tasks')
    inputs = [digest(x) for x in (p,c,ctx)]
    if len(pools)!=2 or len(pools[0])>3 or len(pools[1])>cfg['width']:
        raise ValueError('candidate pool limit')
    rows, seen, control = [], {}, None
    for pool, candidates in enumerate(pools):
        for i, candidate in enumerate(candidates):
            q, strategy = candidate['plan'], candidate['strategy']
            if (type(candidate['index']) is not int or candidate['index'] != i
                    or candidate['binding'] != digest([inputs,i,strategy,q])):
                raise ValueError('candidate binding mismatch')
            validated = verify_plan(p,q,c,ctx)
            events = check_events(p,q,c,ctx)
            mapping = describe_mapping(p,q,c,ctx,validated,evidence,rules)
            checked = check_mapping(p,q,c,ctx,validated,evidence,rules,mapping).as_dict()
            row = {'pool':pool,'binding':candidate['binding'],'strategy':strategy,
                   'plan_digest':digest(q), 'plan':deepcopy(q), 'index':i,
                   'strategy_steps':candidate.get('notes',{}).get('steps'),
                   'plan_status':events['status'], 'plan_violations':events['violations'] +
                   events['plan_check']['violations'], 'mapping':mapping.as_dict(),
                   'mapping_status':checked['status'], 'mapping_errors':checked['violations'],
                   'mapping_gaps':checked['obligations'], 'eligible':False}
            rows.append(row)
            if events['status'] != VALID or checked['status'] != VALID:
                row['reason'] = 'event_or_mapping_rejection'
                continue
            m = metrics(p,q,events['plan_check'])
            row['metrics'] = m
            if 'descriptor_pool' in cfg:
                row['descriptor_cost'] = [int(bool(q.get('load_tr'))), len(q.get('load_tr', {}))]
                row['descriptor_scope'] = digest([p['projection'], ctx, q])
            if strategy == 'per_operation_wait':
                if control is not None:
                    raise ValueError('multiple controls')
                control = row
            if m['peak'] > 2 or m['slots'] > 16:
                row['reason'] = 'bounded_subset'
                continue
            if cfg['predict'] and m['reserved'] > cfg['placement_budget']:
                row['reason'] = 'predicted_reservation'
                continue
            # Only collapse complete, equivalent schedules. Ignore explanatory
            # reasons on waits, never the rule, event, coverage or binding.
            signature = digest({**q,'events':[{k:v for k,v in e.items()
                if k not in ('reasons','source','requested_tasks')} for e in q['events']]})
            row['schedule_digest'] = signature
            row['eligible'] = True
            seen.setdefault(signature,[]).append(row)
    if control is None:
        raise ValueError('unverified per-operation control')
    # Tie-break equal implementations by provenance, not list position.
    unique = []
    for matches in seen.values():
        primary = min(matches, key=lambda r:(r is not control, r['pool'],
                                             r['strategy'] != 'async_ready_first'))
        unique.append(primary)
        for row in matches:
            if row is not primary:
                row['equivalent_to'] = primary['plan_digest']
    def key(row):
        rank = _rank(row['metrics'])
        if 'descriptor_cost' in row:
            return (*rank[:4], *row['descriptor_cost'], *rank[4:])
        if cfg.get('prefer_load'):
            tasks = {t['name']:t for t in p['tasks']}
            cost = sum(_store_first(tasks,g['tasks']) for g in row['metrics']['groups'])
            return (*rank[:4],cost,*rank[4:])
        return rank
    unique.sort(key=key)
    for row in unique:
        x = _rank(row['metrics'])[:4]
        row['pareto'] = not any(y != x and all(a<=b for a,b in zip(y,x))
                                for y in (_rank(other['metrics'])[:4] for other in unique))
    return rows, unique, control


def preview_safely(analysis, source, before, after, original, target, options, identity=None):
    """Run a bounded compiler experiment after ordinary C has been generated."""
    from .rv_shadow_schedule import preview_safely as consume
    from .rv_storage_requirements import describe_storage_requirements
    from .rv_shadow_check import read_ir, check_entry
    from .rv_mixed_check import check_projection, check_result, placement_conflict, metrics, VALID
    from .rv_c_observation import inspect_c
    import tvm
    subset_requested = isinstance(options, dict) and 'subset_study' in options
    out = {'status':'MIXED_PREVIEW_REJECTED','diagnostics':[], 'attempts':[],
           'production_schedule_applied':False, 'board_allowed':False,
           'execution_allowed':False, 'automatic_application_allowed':False, 'H':0,
           'SDK_wait_binding':'UNBOUND','real_backend_admission':'UNKNOWN'}
    try:
        # Inspect only already-loaded compiler handles. No SDK lookup.
        from hashlib import sha256
        from pathlib import Path
        from tvm._ffi import base
        import tilelang
        loaded = {}
        for name, handle in (('compiler', tilelang._LIB), ('tvm', base._LIB)):
            path = Path(handle._name).resolve()
            loaded[name+'_library'] = str(path)
            loaded[name+'_sha256'] = sha256(path.read_bytes()).hexdigest()
        if identity is not None and any(identity.get(k)!=v for k,v in loaded.items()):
            raise ValueError('stale compiler or TVM identity')
        identity = loaded
        cfg = _options(options)
        real = analysis['lifecycle']
        if (check_entry(original)['status'] != VALID or str(target)!=real['scope']['target']
                or analysis['plan_validation']['status']=='INVALID'):
            raise ValueError('unsupported entry, target or original plan')
        index = analysis['allocation_use_index']
        if index['diagnostics']:
            raise ValueError('ambiguous allocation/use index')
        facts = read_ir(before)
        if not any(op['operation']=='tl.tpu.add' for op in facts['operations']):
            raise ValueError('no supported arithmetic')
        observation = inspect_c(real, {'source':source, 'events':analysis['emission_events'],
                                       'format':'rv-copy-add-C-v1'})
        if observation['structure'] != 'MATCHED_SUPPORTED_C_STRUCTURE' or observation['violations']:
            raise ValueError('unsupported control C')
        p,c,ctx = project(real,cfg)
        check_projection(real,p,c,ctx)
        out.update(options=cfg, program=p, contract=c, context=ctx,
                   source_inputs=digest([real, index, source, cfg]),
                   source_identity=deepcopy(identity),
                   source_IR=[tvm.ir.save_json(ir) for ir in (original,before,after)],
                   original_program=digest(real), real_plan_status=analysis['plan_validation']['status'])
        pools, stats, stopped = _candidate_sets(p,c,ctx,cfg)
        rows, ordered, control = compare(p,c,ctx,cfg,pools)
        out.update(search=stats,stopped=stopped,candidates=rows,
                   ranking=[row['plan_digest'] for row in ordered],
                   duplicate_count=sum('equivalent_to' in row for row in rows))

        def roots():
            # Include the source revision, budgets and the entire ranked pool.
            return digest([real, index, source, cfg, out['source_IR'], identity,
                           p, c, ctx, rows, stats, out['ranking']])

        root = roots() if 'execution_study' in cfg else None
        verified = {}
        # Bounded local lifetime only. Never return a TVM handle or charge a
        # second replay to recover a previously materialized assignment.
        assigned = {}

        def attempt(row,trial=None, *, anchored=False):
            q = row['plan']
            spec = dict(program=p, plan=q, contract=c, context=ctx,
                        requirements=describe_storage_requirements(p,q,c,ctx,index,real),
                        placement={'budget':cfg['placement_budget']})
            key = (row['plan_digest'], 'role' if anchored else None if trial is None else trial[2])
            args = {}
            if 'scope_text' in cfg or 'order_study' in cfg:
                def capture(module):
                    if key in assigned:
                        raise ValueError('duplicate assignment')
                    assigned[key] = module
                args['_capture'] = capture
            shadow = consume(analysis,source,before,after,original,target,spec,identity,_trial=trial,**args)
            receipt = {'plan_digest':row['plan_digest'], 'shadow':shadow,
                       'requirements':spec['requirements'], 'status':'CHECK_FAILED'}
            if shadow['status']=='SHADOW_SCHEDULE_OBSERVED':
                if any('placement_witness' not in obj for obj in (shadow, shadow['storage_reference'])):
                    raise ValueError('missing live placement observation')
                receipt['check'] = check_result(analysis,spec,shadow,source,identity,_trial=trial)
                if receipt['check']['status']==VALID:
                    receipt['status'] = 'OBSERVED'
                    receipt['measured'] = metrics(p,shadow['rebound_plan'],shadow['rebound_check']['plan_check'])
                    # Re-enter the original domain from the actual source. Only
                    # event requests and measured storage cross this boundary.
                    from .rv_descriptor_lifetime import fixed_obligations, lifetimes
                    actual = fixed_obligations(analysis, shadow['rebound_plan'])
                    receipt['real_check'] = actual
                    if shadow['rebound_plan'].get('load_tr'):
                        receipt['renamed_real'] = dict(status='UNKNOWN', ownership='UNKNOWN',
                            reason='new register, implicit dependencies and lifetime unbound',
                            fixed_obligations_are_counterfactual=True, synthetic_only=True)
                    if cfg['staged']:
                        from .rv_mixed_completion import staged_check
                        receipt['staged'] = staged_check(analysis,spec,shadow,cfg)
                        if receipt['staged']['status'] == VALID:
                            receipt['descriptor_use'] = lifetimes(
                                real, shadow['rebound_plan'], receipt['staged']['case'], identity)
                            if shadow['rebound_plan'].get('load_tr'):
                                from . import rv_physical_leases as leases
                                ledger = leases.describe(analysis, spec, shadow, identity,
                                                         receipt['descriptor_use'])
                                receipt['physical'] = ledger
                                receipt['physical_check'] = leases.check(
                                    analysis, spec, shadow, cfg, identity, ledger)
                                if receipt['physical_check']['status'] != 'MATCHED':
                                    receipt['status'] = 'CHECK_FAILED'
                                else:
                                    from . import rv_dependency_trace as dep
                                    trace = dep.analyze(shadow, ledger, receipt['staged']['case'])
                                    receipt['dependency'] = trace
                                    receipt['dependency_check'] = dep.check(
                                        analysis, spec, shadow, cfg, ledger, trace)
                                    if receipt['dependency_check']=='INVALID':
                                        receipt['status'] = 'CHECK_FAILED'
                        else:
                            receipt['status'] = 'CHECK_FAILED'
                    if 'address_study' in cfg and shadow['rebound_plan'].get('load_tr'):
                        from .rv_address_feedback import mapping
                        from .rv_address_feedback_check import verify_mapping
                        receipt['actual_mapping'] = mapping(spec,shadow)
                        verify_mapping(spec,shadow,receipt['actual_mapping'])
                        if 'execution_study' in cfg and receipt['status'] == 'OBSERVED':
                            from . import rv_issue_samples as samples
                            if receipt['dependency_check'] == 'MATCHED':
                                points = samples.collect(analysis, spec, receipt, cfg)
                                if samples.check(analysis, spec, receipt, cfg, points) != 'MATCHED':
                                    raise ValueError('invalid V2 issue samples')
                                receipt['sampling'] = points
                                from . import rv_execution_edges, rv_execution_check
                                receipt['intervals'] = samples.interval_report(receipt)
                                if not rv_execution_check.check_intervals(receipt, receipt['intervals']):
                                    raise ValueError('intervals disagree with observed issues')
                                conditional = rv_execution_edges.project(receipt)
                                receipt['conditional'] = conditional
                                status = rv_execution_check.check(analysis, spec, receipt, cfg, conditional)
                                receipt['conditional_check'] = status
                                if status != 'MATCHED':
                                    raise ValueError('execution edge check: '+status)
                    if actual['status'] == 'INVALID':
                        receipt['status'] = 'CHECK_FAILED'
            else:
                ref = shadow.get('storage_reference',{})
                # Only a concrete hard reservation failure is retryable. An
                # identity, value or observation failure terminates selection.
                from .rv_mixed_check import reject_permissions
                reject_permissions(shadow)
                errors = (placement_conflict(analysis, spec, ref, identity)
                          if shadow['status']=='SHADOW_SCHEDULE_REJECTED'
                          and shadow['diagnostics']==['ValueError: live M23 storage/request checks failed']
                          else [])
                if errors:
                    receipt.update(status='PLACEMENT_REFUSED', conflict=errors,
                                   failure_domain=('hard_reservation_budget' if 'reservation_budget_exceeded' in errors
                                                   else 'bounded_separate_placement'))
            if root is not None and receipt['status'] == 'OBSERVED':
                verified[key] = digest(receipt)
            return receipt

        out['control'] = attempt(control)
        if out['control']['status']=='CHECK_FAILED':
            raise ValueError('control materialization/check failed')
        if stats['limited']:
            out['search_stop'] = 'SEARCH_LIMIT'
        if stats['limited'] and not cfg['adaptive']:
            raise ValueError('bounded search attempts exhausted')
        for row in ordered[:4]:
            if row is control:
                receipt = out['control']
            else:
                receipt = attempt(row)
                out['attempts'].append(receipt)
            if receipt['status'] == 'PLACEMENT_REFUSED':
                continue
            if receipt['status'] != 'OBSERVED':
                raise ValueError('non-resource failure; no retry')
            if 'address_study' in cfg:
                from .rv_address_feedback import eligible, propose
                from .rv_address_feedback_check import verify
                options = cfg['address_study']
                comparison = dict(trials=[], selected='baseline', reason='outside_v2_projection')
                out['address_comparison'] = comparison
                base = receipt['shadow']
                if eligible(base):
                    study = propose(base,row['plan'],options)
                    comparison['study'] = study
                    finalists = verify(study,options,base['native_problem'],base['actual_addresses'],
                                       base['allocation_limits'],base['allocated_facts'],row['plan'])
                    for rank,addresses in enumerate(finalists):
                        trial = attempt(row,(study,options,rank))
                        comparison['trials'].append(trial)
                        if (trial['status']!='OBSERVED' or trial['shadow']['actual_addresses']!=addresses
                                or trial['dependency_check']!='MATCHED'):
                            raise ValueError('address experiment failed verification')
                    comparison['reason'] = 'bounded_no_improvement'
                    if finalists:
                        if options['mode']=='history':
                            comparison.update(selected=0,reason='synthetic_history_preference')
                        else:
                            comparison['reason']='no_address_credit_for_counter_or_unknown_mode'
                from .rv_address_feedback_check import verify_choice
                verify_choice(comparison,receipt,row['plan'],options)
                if 'execution_study' in cfg:
                    from .rv_execution_layout import choose
                    from .rv_execution_check import check_choice
                    from .rv_execution_check import _VerifiedInputs
                    requested = cfg['execution_study']
                    if roots() != root:
                        raise ValueError('changed execution study roots')
                    keys = [None, *range(len(comparison['trials']))]
                    checked = [verified[row['plan_digest'], i] for i in keys]
                    seal = _VerifiedInputs(receipt, comparison, requested, checked)
                    inputs = deepcopy((receipt, comparison, requested))
                    choice = deepcopy(choose(*inputs))
                    if (not seal.matches(*inputs) or
                            check_choice(receipt, comparison, requested, choice,
                                         _verified=seal) != 'MATCHED'):
                        raise ValueError('execution-aware selection disagrees')
                    selected = choice['selected']
                    entity = receipt if selected == 'baseline' else comparison['trials'][selected]
                    artifact = entity['shadow']
                    export = dict(request=digest(requested), decision=digest(choice), roots=root,
                                  selected=selected, plan=row['plan_digest'], entity=digest(entity),
                                  positions=artifact['actual_addresses'],
                                  allocated_ir=artifact['schedule_after_address'],
                                  protected_text=artifact['schedule_source'], execution_allowed=False)
                    extra = {}
                    if 'prefix_study' in cfg:
                        from . import rv_mixed_prefix, rv_mixed_prefix_check
                        if 'sampling' not in entity:
                            if 'layout_study' in cfg:
                                out['serial_layout'] = dict(status='UNSUPPORTED',
                                    reason='no checked V2 pair', execution_allowed=False)
                            raise ValueError('mixed prefix requires checked V2')
                        spec = dict(program=p, plan=row['plan'], contract=c, context=ctx,
                                    requirements=entity['requirements'],
                                    placement={'budget':cfg['placement_budget']})
                        prefix = rv_mixed_prefix.describe(deepcopy(entity), deepcopy(export))
                        if rv_mixed_prefix_check.check(
                                analysis,spec,entity,cfg,export,prefix) != 'MATCHED':
                            raise ValueError('mixed prefix verification failed')
                        extra.update(wait_prefix=prefix)
                    if 'snapshot_study' in cfg:
                        from . import rv_snapshot_scope, rv_snapshot_check
                        model = cfg['snapshot_study']
                        control_ir = rv_snapshot_scope.plan(deepcopy(entity), deepcopy(choice),
                                                           deepcopy(model),
                                                           **({'_paired':True} if 'role_study' in cfg else {}))
                        verdict = rv_snapshot_check.check(entity, choice, model, control_ir)
                        if verdict != 'MATCHED':
                            raise ValueError('snapshot control verification: '+verdict)
                        extra.update(snapshot=deepcopy(control_ir), snapshot_check=verdict)
                        if 'scope_text' in cfg:
                            if control_ir['status']=='CONDITIONAL':
                                from . import rv_scope_text, rv_scope_text_check
                                handle = assigned[row['plan_digest'], None if selected=='baseline' else selected]
                                args = deepcopy((p,entity,export,prefix,model,control_ir))
                                native = deepcopy(rv_scope_text.describe(handle,target,*args))
                                status = rv_scope_text_check.check(
                                    analysis,spec,entity,cfg,export,prefix,choice,control_ir,native)
                                if status!='MATCHED':
                                    raise ValueError('native scope verification: '+status)
                                extra.update(native_scopes=native, scope_text_check=status)
                            else:
                                extra.update(scope_text_check='WITHHELD_'+control_ir['status'])
                    if 'load_reference' in cfg:
                        from . import rv_load_reference as loads, rv_load_reference_check as audit
                        serial = out['control']
                        serial_spec = dict(spec, plan=control['plan'], requirements=serial['requirements'])
                        if (verified[control['plan_digest'], None] != digest(serial)
                                or root != roots() or not seal.matches(receipt, comparison, requested)
                                or check_choice(receipt, comparison, requested, choice,
                                                _verified=seal) != 'MATCHED'):
                            raise ValueError('stale load reference inputs')
                        text = extra.get('native_scopes')
                        view = loads.describe(*deepcopy((p,serial,entity,source,export,prefix,text)))
                        if audit.audit(analysis,spec,serial_spec,serial,entity,cfg,source,
                                       export,prefix,text,view) != 'MATCHED':
                            raise ValueError('load reference mismatch')
                        extra['load_reference'] = deepcopy(view)
                        if 'role_study' in cfg:
                            from . import rv_role_layout, rv_role_layout_check
                            charges = dict(primary=comparison['study']['attempts'],
                                           replays=len(comparison['trials']), extra=0)
                            out['role_charges'] = charges

                            def replay(t):
                                study, opts, rank = t
                                if (charges['extra'] or charges['replays']>=4 or
                                        charges['primary']+study['attempts']>4096):
                                    raise ValueError('role study budget')
                                charges['extra'] = 1
                                charges['proposed'] = study['attempts']
                                charges['attempted'] = digest(t)
                                trial = attempt(row,t,anchored=True)
                                charges['outcome'] = trial['status']
                                return trial

                            def emit(t,x,cuts,overlay):
                                return rv_scope_text.describe(assigned[row['plan_digest'],'role'],
                                                              target,p,t,x,cuts,model,overlay)

                            anchor = rv_role_layout.compare(
                                *deepcopy((view,receipt,choice,cfg,comparison)), replay, emit)
                            if (charges['extra']!=int('trial' in anchor)
                                    or ('trial' in anchor and (
                                        charges['attempted']!=digest((anchor['study'],anchor['options'],0))
                                        or verified.get((row['plan_digest'],'role'))!=digest(anchor['trial'])))):
                                raise ValueError('role assignment changed after verification')
                            if rv_role_layout_check.audit(analysis,spec,cfg,view,receipt,choice,
                                                         comparison,anchor) != 'MATCHED':
                                raise ValueError('role comparison failed independent verification')
                            extra['role_comparison'] = deepcopy(anchor)
                            if 'layout_study' in cfg and 'trial' not in anchor:
                                extra['serial_layout'] = dict(
                                    status='BOUNDED' if anchor['status']=='BOUNDED' else 'UNSUPPORTED',
                                    reason='no role assignment', execution_allowed=False)
                            elif 'order_study' in cfg:
                                from . import rv_order, rv_order_check
                                key = (row['plan_digest'], 'role')
                                frozen = digest([anchor, view, extra, choice, export, charges])
                                variants = rv_order.describe(
                                    after, assigned.get(key), target, deepcopy(cfg),
                                    deepcopy(anchor), source, deepcopy(identity), deepcopy(p))
                                if (digest([anchor, view, extra, choice, export, charges]) != frozen
                                        or rv_order_check.audit(
                                            analysis, spec, cfg, out['source_IR'], source,
                                            identity, anchor, variants,
                                            role_inputs=(view, receipt, choice, comparison)) != 'MATCHED'):
                                    raise ValueError('invalid ordered comparison')
                                extra['ordered'] = deepcopy(variants)
                                if 'subset_study' in cfg:
                                    from .rv_pair_subset_check import checked
                                    extra['pair_subset'] = checked(
                                        target, assigned[key], analysis, spec, cfg, anchor, variants,
                                        identity, out['source_IR'])
                                if 'pcie_pair_study' in cfg:
                                    from .rv_pcie_pair import checked
                                    extra['pcie_pair'] = checked(
                                        target, assigned[key], (analysis, spec, cfg, anchor, variants,
                                                                identity, out['source_IR']))
                                if 'late_model_study' in cfg:
                                    from .rv_late_model import checked
                                    extra['late_model_unit'] = checked(
                                        target, assigned[key], (analysis, spec, cfg, anchor, variants, identity))
                                if 'first_pair_study' in cfg:
                                    from .rv_first_pair import describe
                                    extra['first_pair_units'] = describe(
                                        target, assigned[key], analysis, spec, cfg,
                                        anchor, variants, identity)
                                    if 'direction_study' in cfg:
                                        extra['direction_units'] = _direction_matrix(
                                            target, assigned[key], extra['first_pair_units'],
                                            (analysis, spec, cfg, anchor, variants, identity))
                                if 'layout_study' in cfg:
                                    version = cfg['order_study']['version']
                                    static = version == rv_order_check.ET_REL_VERSION
                                    test_unit = version == rv_order_check.MODEL_UNIT_VERSION
                                    kept = [] if static or test_unit else None
                                    layout = _layout(target, spec, anchor, variants, cfg, kept)
                                    extra['serial_layout'] = layout
                                    if test_unit:
                                        extra['model_test_units'] = _model_pair(
                                            target, assigned[key], kept,
                                            (spec, cfg, anchor, variants, layout, identity))
                                    elif static:
                                        extra['static_objects'] = _static_pair(
                                            target, assigned[key], kept,
                                            (spec, cfg, anchor, variants, layout, identity))
                    if roots() != root or not seal.matches(receipt, comparison, requested):
                        raise ValueError('stale execution study at export')
                    out.update(execution_choice=choice, execution_export=deepcopy(export), **extra)
            if 'layout_study' in cfg and 'serial_layout' not in out:
                out['serial_layout'] = dict(status='UNSUPPORTED', execution_allowed=False,
                                            reason='no checked role pair')
            out['baseline_selected'] = row['pool']==0
            out.update(status='MIXED_SHADOW_OBSERVED', selected=row['plan_digest'],
                       shadow_event_order_applied=True, shadow_schedule_text_generated=True)
            break
        else:
            raise ValueError('no checked placement in bounded pool')
    except Exception as exc:
        out['diagnostics'].append(type(exc).__name__+': '+str(exc))
    if isinstance(options, dict) and 'pcie_pair_study' in options and 'pcie_pair' not in out:
        from .rv_order_check import CLOSED
        from .rv_pcie_pair_check import VERSION
        out['pcie_pair'] = dict(CLOSED, version=VERSION, SAFE_TO_RUN=False, status='UNSUPPORTED',
                                reason='no verified PCIe role pair or unsupported request')
    if isinstance(options, dict) and 'late_model_study' in options and 'late_model_unit' not in out:
        from .rv_order_check import CLOSED
        from .rv_late_model_check import VERSION
        out['late_model_unit'] = dict(CLOSED, version=VERSION, SAFE_TO_RUN=False, status='UNSUPPORTED',
                                      reason='no verified role pair or unsupported request')
    if isinstance(options, dict) and 'direction_study' in options and 'direction_units' not in out:
        from .rv_order_check import CLOSED
        from .rv_pair_direction_check import VERSION
        out['direction_units'] = dict(CLOSED, version=VERSION, SAFE_TO_RUN=False, status='UNSUPPORTED',
                                      reason='no verified first pair or unsupported request')
    if subset_requested and 'pair_subset' not in out:
        out['pair_subset'] = dict(status='UNSUPPORTED', execution_allowed=False,
                                  reason='no verified role plan or unsupported request')
    return deepcopy(out)


def _direction_matrix(target, mod, controls, roots):
    from .rv_order_check import CLOSED
    from .rv_pair_direction import describe_matrix
    from .rv_pair_direction_check import VERSION, audit
    try:
        # Only the immutable controls and roots outside the producer are
        # admissible references, even if a returned digest is self-consistent.
        result = describe_matrix(target, mod, deepcopy(controls), *deepcopy(roots))
        if result['status'] == 'OBSERVED':
            audit(roots, controls, result)
            return deepcopy(result)
        status = result['status']
        if status not in ('INVALID', 'BOUNDED', 'UNSUPPORTED'):
            raise ValueError('unknown direction status')
        reason = str(result['reason'])
    except Exception as exc:
        status = 'BOUNDED' if isinstance(exc, TimeoutError) else 'INVALID'
        reason = str(exc)[:240]
    return dict(CLOSED, version=VERSION, SAFE_TO_RUN=False, status=status, reason=reason)


def _layout(target, spec, anchor, ordered, cfg, kept=None):
    # A failed contrast cannot displace a verified role assignment.
    from . import rv_order_layout, rv_order_layout_check
    from .rv_order_check import CLOSED
    charge = dict(restored=0, replays=0, native=0)
    inputs = spec, anchor, ordered, cfg
    budget = anchor['replays']
    out = dict(CLOSED, version=rv_order_layout_check.VERSION, charges=charge)
    if budget >= 4 or anchor['study']['limited']:
        return dict(out, status='BOUNDED', reason='placement budget')
    try:
        local = deepcopy(inputs)
        native = []
        result = rv_order_layout.describe(target, *local, charge, native.append,
                                          **({} if kept is None else {'keep': kept.append}))
        if native != [digest(result['material'])]:
            raise ValueError('changed serial native evidence')
        if digest(local) != digest(inputs) or charge != dict(restored=1, replays=1, native=1):
            raise ValueError('serial layout inputs changed')
        rv_order_layout_check.audit(*inputs, result)
        return dict(out, status='OBSERVED', result=deepcopy(result))
    except TimeoutError as exc:
        return dict(out, status='BOUNDED', reason=str(exc))
    except Exception as exc:
        return dict(out, status='INVALID', reason=type(exc).__name__+': '+str(exc))


def _static_pair(target, assigned, kept, roots):
    from .rv_order_check import ET_REL_VERSION
    from .rv_serial_objects import describe_pair
    from .rv_serial_objects_check import audit_pair
    return _checked_pair(target, assigned, kept, roots, describe_pair, audit_pair, ET_REL_VERSION)


def _model_pair(target, assigned, kept, roots):
    from .rv_order_check import MODEL_UNIT_VERSION
    from .rv_serial_objects import describe_model_pair
    from .rv_serial_objects_check import audit_model_pair
    return _checked_pair(target, assigned, kept, roots, describe_model_pair, audit_model_pair,
                         MODEL_UNIT_VERSION)


def _checked_pair(target, assigned, kept, roots, describe_pair, audit_pair, version):
    from .rv_order_check import CLOSED
    try:
        observed = describe_pair(target, assigned, kept, *deepcopy(roots))
        if observed['status'] == 'OBSERVED':
            audit_pair(roots, observed)
            return deepcopy(observed)
        status = observed['status']
        if status not in ('UNSUPPORTED', 'BOUNDED', 'INVALID'):
            raise ValueError('unknown static status')
        reason = str(observed['reason'])
    except Exception as exc:
        status, reason = 'INVALID', str(exc)[:300]
    return dict(CLOSED, version=version, SAFE_TO_RUN=False, status=status, reason=reason)
