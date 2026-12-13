# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent finite mixed-Shadow relations. No search, lowering or TVM."""
from collections import Counter, defaultdict
from copy import deepcopy

from .rv_contracts import digest, known
from .rv_mapping_types import wire_equal
from .rv_resources import bounds, original_capacity
from .rv_native_facts import independent_reservation, read_assignment, need
from .rv_shadow_check import check_addresses, check_facts, symbolic_flow
from .rv_shadow_schedule_check import check_c, check_relation

VALID = 'VALID_UNDER_CONTRACT'


def check_projection(source, p, c, ctx):
    """Undo only admissible projection differences and match the entire source."""
    projection = p['projection']
    if (projection['source_program_digest'] != digest(source)
            or projection['source_scope'] != source['scope']
            or source['scope']['programming_model'] != 'rv'
            or ctx['domain'] != 'synthetic_test' or c['kind'] != 'synthetic'
            or p['scope'] != c['scope'] or p['scope']['code_id'] != 'projection:' + digest(source)
            or source['scope']['runtime_mode'] != 'cmodel'
            or '-mcpu=bm1690e' not in source['scope']['target'].split()):
        raise ValueError('unbound RV source or test scope')
    if 'descriptor_pool' in projection or 'descriptor_pool' in ctx:
        from .rv_descriptor_check import spare
        spare(projection['descriptor_pool'])
        if (not wire_equal(projection['descriptor_pool'], ctx.get('descriptor_pool')) or
                known(c['facts']['configuration_capture_at_issue'], c) is not False or
                'configuration_read_complete_on_issue_return' in c['facts']):
            raise ValueError('descriptor scenario mismatch')
    fields = c['facts'].get('configuration_read_complete_on_issue_return')
    if fields is not None and (fields.get('source') != [digest(source), digest(p['scope']), 'tl.tpu.copy']
            or known(fields,c) != ['state:GR32','state:TR8','state:TR9']
            or known(c['facts']['configuration_capture_at_issue'],c) is not False):
        raise ValueError('unbound DMA field assumption')
    restored = deepcopy(p)
    del restored['projection']
    restored['scope'] = source['scope']
    if restored['obligations'] or any(o.get('domain') != 'SDK_internal_effects' for o in source['obligations']):
        raise ValueError('unresolved source obligations')
    restored['obligations'] = source['obligations']
    entries = list(restored['objects'].values())
    for task in restored['tasks']:
        if (task['unknown'] or task['source'].get('execution_condition') != 'finite_unconditional'
                or task['source'].get('implicit_scratch') != 'none_emitted_for_supported_Copy_Add; SDK internals UNKNOWN'):
            raise ValueError('unsupported operation effects')
        op = task['operation']
        modes = {'tl.tpu.copy':[1,2], 'tl.tpu.add':[2,1,1]}.get(op)
        accesses = task['accesses']
        if not wire_equal(modes, [a['mode'] for a in accesses]) or any(a['may_alias'] for a in accesses):
            raise ValueError('operand effect or alias')
        states = {s['storage'] for s in task['states']}
        required = {('LMEM','LMEM','LMEM'): {'state:TR8','state:TR9','state:TR10',
                                               'state:CFG:satu','state:CFG:round_mode'},
                    ('GMEM','LMEM'): {'state:GR32','state:TR9'},
                    ('LMEM','GMEM'): {'state:TR8','state:GR32'}}
        if (states != required.get(tuple(a['space'] for a in accesses)) or
                len(states) != len(task['states']) or any(s['mode'] != 3 for s in task['states'])):
            raise ValueError('configuration footprint')
        entries.extend(accesses)
    for a in entries:
        if a['space'] == 'LMEM':
            if a['native']['envelope'] != 'exact_full_all_lanes':
                raise ValueError('projection precision not declared')
            a['native']['envelope'] = 'all_lanes_conservative'
    if not wire_equal(restored, source):
        raise ValueError('source changed outside permitted projection')
    resource, bad, gaps = bounds(p, ctx)
    if bad or gaps or resource['outstanding'] > 2:
        raise ValueError('unverified resources')
    if original_capacity(source) != (262144, False):
        raise ValueError('unmatched source capacity')
    return resource


def metrics(p, q, checked):
    """Use independent cell/lease history for live union. Count each used slot once."""
    tasks = {t['name']:t for t in p['tasks']}
    indices = {n:i for i,n in enumerate(tasks)}
    families = defaultdict(dict)
    prefix, pending, groups = [], [], []
    versions = []
    for e in q['events']:
        if e['kind'] == 'issue':
            name = e['task']
            pending.append(name)
            prefix.append(name)
            for aid in q['bindings'][name]:
                alloc = q['allocations'][aid]
                if alloc['space'] == 'LMEM':
                    native = alloc['native']
                    size, align = native['bytes_per_lane'], native['alignment']
                    family = p['objects'][alloc['object']]['native']['input_lexical_scope']
                    families[family][native['address']] = ((size+align-1)//align)*align
                    versions.append(alloc['version'])
        if e['kind'] == 'wait':
            counts = Counter(tasks[n]['resource'] for n in pending)
            mixed = 'tensor_arithmetic' in counts and 'tensor_dma' in counts
            cross = mixed and len({digest(tasks[n]['iteration']) for n in pending}) > 1
            groups.append({'tasks':pending, 'covers':list(prefix), 'by_class':dict(counts),
                           'mixed':mixed, 'cross':cross})
            pending = []
    sizes = [size for f in families.values() for size in f.values()]
    m = checked['structural_metrics']
    return {'groups':groups, 'waits':len(groups), 'cross':sum(g['cross'] for g in groups),
            'mixed':sum(g['mixed'] for g in groups), 'peak':m['peak_in_flight_tasks'],
            'peak_by_class':{k:max(g['by_class'].get(k,0) for g in groups)
                             for k in ('tensor_arithmetic','tensor_dma')},
            'active':m['peak_live_bytes_per_lane'], 'reserved':sum(sizes),
            'highest_end':max(address+size for f in families.values() for address,size in f.items()),
            'slots':len(sizes), 'family_slots':{k:len(f) for k,f in families.items()},
            'order':[[indices[n] for n in g['tasks']] for g in groups], 'versions':versions}


def check_result(real, spec, result, ordinary, identity, *, _trial=None):
    """Cross-check actual observations by source, independently of the chooser."""
    bad = []
    def require(condition, why):
        if not condition:
            bad.append(why)
    try:
        p,q,c,ctx,req = (spec[k] for k in ('program','plan','contract','context','requirements'))
        reject_permissions(result)
        require(('address_trial' in result)==(_trial is not None), 'unscoped placement')
        if _trial is not None:
            require('placement_witness' in result and q.get('load_tr'), 'missing V2 baseline')
        source = real['lifecycle']
        resource = check_projection(source,p,c,ctx)
        from .rv_storage_requirements import check_storage_requirements
        index = real['allocation_use_index']
        checked = check_storage_requirements(p,q,c,ctx,index,source,req)
        require(checked['structural_status']=='MATCHED_REQUIREMENTS' and checked['status'] != 'INVALID',
                'invalid source request')
        require(wire_equal(result['source_identity'], identity)
                and result['source_inputs']==digest([source,spec]), 'stale source or compiler')
        kind = 'RV_MIXED_SHADOW_TEXT_UNBOUND_V1'
        if q.get('load_tr'):
            kind = 'RV_MIXED_SHADOW_TEXT_UNBOUND_V2'
            require(result['synthetic_only'] is True and result['descriptor_ownership']=='UNKNOWN',
                    'descriptor ownership')
        require(result['kind']==kind and result['SDK_wait_binding']=='UNBOUND'
                and result['real_backend_admission']=='UNKNOWN' and wire_equal(result['H'],0)
                and all(result[k] is False for k in ('production_schedule_applied','execution_allowed',
                                                     'board_allowed','automatic_application_allowed')),
                'permission or outlet mismatch')
        ref = result['storage_reference']
        require(result['status']=='SHADOW_SCHEDULE_OBSERVED' and ref['status']=='SHADOW_STORAGE_OBSERVED'
                and result['shadow_event_order_applied'] is True and result['shadow_schedule_text_generated'] is True
                and ref['real_semantic_admission']=='UNKNOWN', 'status mismatch')
        from .rv_shadow_check import check_c as check_storage_c
        def code(text, analysis):
            return {'source':text,'events':analysis['emission_events'],'format':'rv-copy-add-C-v1'}
        require(wire_equal(ref['source_identity'],identity), 'stale storage compiler')
        # Legacy snapshots omit both witnesses. A present pair must replay;
        # a live preview separately requires the pair even on first-fit success.
        require(('placement_witness' in ref)==('placement_witness' in result),
                'incomplete native observations')
        for key in ('storage_check','allocated_storage_check','C_relation_check'):
            require(ref[key]['status']==VALID,'storage decision mismatch')
        require(ref['candidate_rebinding']['validation']['status']==VALID,
                'invalid storage plan validation')
        prior = check_storage_c(source,code(ordinary,real),ref['shadow_analysis']['lifecycle'],
                                code(ref['shadow_source'],ref['shadow_analysis']))
        require(prior['status']==VALID, 'original or storage C changed')
        limits = result['allocation_limits']
        require(wire_equal(limits, {'budget':spec['placement']['budget'], 'reserved':resource['reserved']})
                and limits['budget'] <= resource['budget'], 'placement changed')
        require(wire_equal(ref['resource_conditions']['original'],ctx['resources'])
                and wire_equal(ref['resource_conditions']['offline_limits'],limits)
                and wire_equal(ref['request_check'],checked)
                and ref['entry_check']['status']==VALID
                and ref['entry_check']['input_IR']==index['stages']['input']['ir_digest'],
                'unbound resource or entry observation')
        original = ref['original_facts']
        require(original['IR_digest']==index['stages']['before_address']['ir_digest'], 'stale original IR')
        owners = {}
        for key,ir in [('shadow_facts','shadow_before_address'), ('allocated_facts','shadow_after_address')]:
            facts = ref[key]
            require(digest(ref[ir])==facts['IR_digest'], 'stale materialized facts')
            storage = check_facts(original,facts,source,index,req,ref['provenance'])
            require(storage['status']==VALID, 'invalid materialized IR')
            owners = storage['slot_to_owner']
        # TVM may reserialize Map entries in a different order on load.
        # Bind both serializations, then compare all node and ownership facts.
        loaded = result['reference_facts']
        require(digest(result['reference_IR']) == loaded['IR_digest'] and
                wire_equal({**loaded,'IR_digest':ref['shadow_facts']['IR_digest']},ref['shadow_facts']),
                'stale storage reference')
        rebound = result['rebound_plan']
        for record,plan in ((ref,ref['candidate_rebinding']['plan']), (result,rebound)):
            addresses = record['actual_addresses']
            problem = record['native_problem']
            materialized = record is ref
            stage = 'shadow' if materialized else 'schedule'
            tags = None
            if not materialized:
                from .rv_shadow_schedule_check import span_prefix, source_tag
                stem = span_prefix(loaded,p)
                numbers = {t['name']:str(i) for i,t in enumerate(p['tasks'])}
                tags = [source_tag(stem,p,int(numbers[n]),q) for n in record['allocated_facts']['source_tasks']]
            af = record['allocated_facts']
            actual, offsets = read_assignment(record[stage+'_after_address'],af,tags)
            require(wire_equal([actual,offsets],[problem,addresses]), 'IR address or problem mismatch')
            # check_native reads the IR before event provenance is attached.
            native_facts = {k:v for k,v in af.items() if k!='source_tasks'}
            geometry = check_addresses(actual,offsets,native_facts,owners,limits)
            require(wire_equal(record['address_check'],dict(geometry,actual_problem=actual,
                    actual_addresses=offsets,actual_IR=af['IR_digest'])), 'invalid native receipt')
            if 'placement_witness' in record:
                initial = record['shadow_facts' if materialized else 'scheduled_facts']
                if materialized:
                    _request_source(record,spec,index)
                want, errors = _placements(record, initial, owners, limits, tags)
                if not materialized and _trial is not None:
                    from .rv_address_feedback_check import verify
                    study, options, rank = _trial
                    need(not errors and type(rank) is int and rank>=0 and
                         wire_equal(result['address_trial'],dict(study=digest(study),rank=rank)),
                         'invalid placement experiment')
                    want = verify(study,options,problem,want,limits,initial,q)[rank]
                require(wire_equal(want,offsets), 'placement selection differs from actual IR')
            require(geometry['status']==VALID, 'native geometry or reservation')
            require(wire_equal(record['address_check']['actual_addresses'],addresses) and
                    wire_equal(record['address_check']['actual_problem'],problem), 'address receipt')
            # Restore the original proposal by undoing only measured fields.
            restored = deepcopy(plan)
            for unused in req['unused_local_entries']:
                require(unused['binding'] not in restored['allocations'], 'phantom slot')
                restored['allocations'][unused['binding']] = unused['allocation']
            if rebound.get('load_tr'):
                report = (ref['candidate_rebinding'] if materialized else record)['actual_native_by_binding']
                names = ([t['name'] for t in p['tasks']] if materialized else af['source_tasks'])
                decoded = record[stage+'_analysis']['lifecycle']['tasks']
                need(set(report)=={u['binding'] for u in req['uses']}, 'native binding set')
            for u in req['uses']:
                bid = u['binding']
                native = plan['allocations'][bid]['native']
                owner = owners[u['slot']]
                require(native['address']==addresses[owner] and
                        native['bytes_per_lane']==problem['buffers'][owner]['size']
                        and native['envelope']=='all_lanes_conservative', 'native binding')
                if rebound.get('load_tr'):
                    source_arg = decoded[names.index(u['task'])]['accesses'][u['operand']]
                    require(wire_equal(report[bid],source_arg['native']) and all(
                        wire_equal(report[bid][k],native[k]) for k in (
                            'address','bytes_per_lane','alignment','padding','layout','lanes',
                            'bank_count','bank_bytes','banks_touched_per_lane_envelope','envelope')),
                        'inconsistent V2 native binding observation')
                width = problem['bank_size']
                first = addresses[owner] // width
                last = (addresses[owner]+problem['buffers'][owner]['size']-1) // width
                require(native['banks_touched_per_lane_envelope']==list(range(first,last+1)),
                        'stale bank envelope')
                for k in ('address','envelope','banks_touched_per_lane_envelope'):
                    restored['allocations'][bid]['native'][k] = q['allocations'][bid]['native'][k]
            require(wire_equal(q, restored), 'plan changed beyond physical rebinding')
        for facts,ir,plan,binding in [('scheduled_facts','schedule_before_address',q,'event_binding'),
                                      ('allocated_facts','schedule_after_address',rebound,'allocated_event_binding')]:
            observed = result[facts]
            require(digest(result[ir])==observed['IR_digest'], 'stale scheduled facts')
            relation = check_relation(ref['shadow_facts'],observed,p,plan,c,ctx,result[binding])
            key = 'allocated_IR_check' if facts=='allocated_facts' else 'IR_check'
            ev = 'rebound_check' if facts=='allocated_facts' else 'event_check'
            require(relation['status']==VALID and result[key]['status']==VALID
                    and result[ev]['status']==VALID, 'event/plan/source relation')
        actual = result['allocated_facts']
        trace = symbolic_flow(original,[t['name'] for t in source['tasks']])
        require(trace==symbolic_flow(actual,actual['source_tasks']), 'ordered expressions or GMEM writes')
        analysis = result['schedule_analysis']
        actual_code = code(result['schedule_source'],analysis)
        if rebound.get('load_tr'):
            from .rv_descriptor_check import check_native
            check_native(p,rebound,c,ctx,result['native_descriptor'],stem)
        observed = check_c(analysis['lifecycle'],actual_code,actual['source_tasks'],rebound,ref['shadow_source'],
                           descriptor_pool=ctx.get('descriptor_pool'))
        require(observed['status']==VALID and result['C_check']['status']==VALID
                and wire_equal(observed['waits'],result['C_check']['waits'])
                and wire_equal(result['wrapper_SDK_calls'],1), 'final guarded C')
        calls = analysis['lifecycle']['tasks']
        require(len(calls)==len(actual['operations']), 'operation count')
        for op,t in zip(actual['operations'], calls):
            operands = observed['observation']['instances'][t['name']]['operands']
            require(op['operation']==t['operation'] and len(op['accesses'])==len(operands), 'operation kind or arity')
            for a,b in zip(op['accesses'],operands):
                require(a['space']==b['space'], 'space')
                if a['space']=='LMEM':
                    require(b['native_address']==result['actual_addresses'][a['owner']], 'local routing')
                else:
                    offset = (a['region'][0][0]*a['shape'][1]+a['region'][1][0])*2
                    require(b['base']==a['owner'] and b['byte_offset']==offset, 'external routing')
    except (ValueError,KeyError,IndexError,TypeError,AttributeError,RecursionError,OverflowError) as exc:
        bad.append(str(exc))
    return {'status':'INVALID' if bad else VALID, 'violations':bad, 'execution_allowed':False}


def _conflict(real, spec, ref, identity):
    """Retry only after reproducing both placement failures on the same input."""
    if (ref.get('status')!='SHADOW_REJECTED' or 'actual_addresses' in ref
            or ref.get('diagnostics') != ['ValueError: insufficient or invalid conservative storage reservation']
            or 'reservation_check' not in ref):
        return []
    from .rv_storage_requirements import check_storage_requirements
    p, q, c, ctx, req = (spec[k] for k in ('program', 'plan', 'contract', 'context', 'requirements'))
    source, index = real['lifecycle'], real['allocation_use_index']
    resource = check_projection(source, p, c, ctx)
    limits = {'budget': spec['placement']['budget'], 'reserved': resource['reserved']}
    request = check_storage_requirements(p, q, c, ctx, index, source, req)
    facts = ref['shadow_facts']
    storage = check_facts(ref['original_facts'], facts, source, index, req, ref['provenance'])
    if (not wire_equal(ref['source_identity'], identity)
            or not wire_equal(ref['request_check'], request)
            or request['structural_status'] != 'MATCHED_REQUIREMENTS' or request['status'] == 'INVALID'
            or not wire_equal(ref['storage_check'], storage) or storage['status'] != VALID
            or ref['original_facts']['IR_digest'] != index['stages']['before_address']['ir_digest']
            or digest(ref['shadow_before_address']) != facts['IR_digest']
            or limits['budget'] > resource['budget']
            or not wire_equal(limits, ref['resource_conditions']['offline_limits'])):
        return []
    need(ref['entry_check']['status']==VALID
         and ref['entry_check']['input_IR']==index['stages']['input']['ir_digest']
         and wire_equal(ref['resource_conditions']['original'],ctx['resources']),
         'stale rejected placement')
    reject_permissions(ref)
    _request_source(ref, spec, index)
    _, errors = _placements(ref, facts, storage['slot_to_owner'], limits)
    return errors


def reject_permissions(tree):
    """No attachment in this offline domain can grant execution."""
    if isinstance(tree, dict):
        for key,value in tree.items():
            if key in ('execution_allowed','board_allowed','automatic_application_allowed',
                       'execution_authorized','execution_authorization','production_schedule_applied',
                       'production_applied','async_schedule_applied','applied','applied_to_IR',
                       'compile_allowed','private_build_allowed','executable'):
                need(value is False, 'permission conflict: '+key)
            elif key in ('real_semantic_admission','real_backend_admission',
                         'real_command_credits','real_reserved_regions'):
                need(value=='UNKNOWN','admission conflict')
            elif key=='SDK_wait_binding':
                need(value=='UNBOUND','wait mapping conflict')
            elif key == 'H':
                need(wire_equal(value,0), 'unexpected configuration hoist')
            reject_permissions(value)
    elif isinstance(tree,(list,tuple)):
        for value in tree:
            reject_permissions(value)


def _request_source(record, spec, index):
    raw = record['placement_witness']['input']
    p,q,c,x,request = (spec[k] for k in ('program','plan','contract','context','requirements'))
    need(digest(raw)==index['stages']['before_address']['ir_digest'] and
         record['source_inputs']==digest([raw,p,q,c,x,index,request]), 'placement input identity')


def _placements(record, facts, owners, limits, tags=None):
    witness = record['placement_witness']
    problem,_ = read_assignment(witness['problem'],facts,tags,problem_only=True)
    greedy,offsets = read_assignment(witness['greedy'],facts,tags)
    stage = 'greedy' if tags is None else 'default'
    need(wire_equal(greedy,problem) and wire_equal(problem,record['native_problem'])
         and wire_equal(offsets,record[stage+'_addresses']), 'native placement inputs')
    first = check_addresses(problem,offsets,facts,owners,limits)
    check = record['greedy_check' if tags is None else 'default_address_check']
    need(wire_equal(first,check), 'inconsistent greedy assessment')
    if first['status']==VALID:
        need('reservation_check' not in record and 'reservation_addresses' not in record,
             'unexpected second placement')
        return offsets,[]
    need(set(first['violations']) <= {'distinct_slots_overlap','reserved_overlap',
                                     'reservation_budget_exceeded'}, 'invalid greedy placement')
    expected = independent_reservation(problem,limits)
    if tags is None:
        need(wire_equal(record['reservation_addresses'],expected),'forged separate reservation')
    second = check_addresses(problem,expected,facts,owners,limits)
    need(wire_equal(second,record['reservation_check']) and
         set(second['violations']) <= {'native_capacity','reservation_budget_exceeded'},
         'inconsistent reservation assessment')
    return expected,second['violations']


def placement_conflict(real, spec, ref, identity):
    """Only independently reproducible placement failures allow reselection."""
    try:
        return _conflict(real,spec,ref,identity)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,OverflowError,RecursionError):
        return []
