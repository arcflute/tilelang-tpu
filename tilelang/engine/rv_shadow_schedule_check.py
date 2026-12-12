# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent finite event/IR/C relations. No consumer or emitter imports.

Saved node observations are replayable with the standard library. Live readers
add actual TIR ownership and source-span validation. This is not SDK admission.
"""
from copy import deepcopy
import re
from .rv_contracts import digest, known
from .rv_mapping_types import wire_equal
from .rv_plan_verify import verify_plan
from . import rv_shadow_check as storage

GUARD = '#error TILELANG_RV_SHADOW_SCHEDULE_UNBOUND_DO_NOT_COMPILE\n'
MIXED_GUARD = '#error TILELANG_RV_MIXED_SHADOW_UNBOUND_DO_NOT_COMPILE\n'
MARKER = '__tilelang_shadow_wait'
MAX_EVENTS = 128


def check_events(p, q, c, ctx):
    """Keep original program order/dependencies; inspect the candidate itself."""
    validation = verify_plan(p, q, c, ctx).as_dict()
    # Legacy full-chain validation checks final completion/host visibility, but
    # is not the separate kernel-return ownership check. Require BOTH here.
    from .rv_validation_boundary import kernel_context
    exit_context=kernel_context(ctx,code_identity={'source':digest(p),'plan':digest(q)})
    exit_check=verify_plan(p,q,c,exit_context).as_dict()
    bad, gaps = [], []
    order, waits, issued = [], [], []
    try:
        events = q['events']; tasks = {t['name']: t for t in p['tasks']}
        if not 1 <= len(tasks) <= 32 or not 3 <= len(events) <= MAX_EVENTS:
            raise ValueError('event/task budget')
        i = 0
        while i < len(events):
            e = events[i]
            if e['kind'] == 'configure':
                n = e['task']
                if n not in tasks or n in issued or i+1 == len(events) or events[i+1] != {'kind':'issue','task':n}:
                    raise ValueError('configure_issue_adjacency_or_task_coverage')
                order.append(n); issued.append(n); i += 2
            elif e['kind'] == 'wait':
                if (not issued or i == 0 or events[i-1]['kind'] != 'issue' or
                    len(e['covers']) != len(set(e['covers'])) or set(e['covers']) != set(issued)):
                    raise ValueError('wait_must_cover_exact_actual_issue_prefix')
                rule = c.get('waits',{}).get(e['rule'],{})
                if e.get('coverage_model') != 'all_prior_tasks' or rule.get('coverage') != 'all_prior_tasks':
                    gaps.append('all_prior_wait_coverage_not_bound_for_this_outlet')
                waits.append({'event_id':i,'after_nodes':len(order),'covers':list(issued)})
                i += 1
            else:raise ValueError('unknown_or_separated_event')
        if set(issued) != set(tasks) or events[-1]['kind'] != 'wait':raise ValueError('task_coverage_or_final_drain')
        stores = [t['name'] for t in p['tasks'] if any(a['space']=='GMEM' and a['mode'] & 2 for a in t['accesses'])]
        if [n for n in order if n in stores] != stores:raise ValueError('GMEM_store_relative_order')
    except (ValueError,TypeError,KeyError,IndexError) as exc:bad.append(str(exc))
    status = ('INVALID' if bad or 'INVALID' in (validation['status'],exit_check['status']) else
              'UNKNOWN' if gaps or 'UNKNOWN' in (validation['status'],exit_check['status']) else validation['status'])
    if ctx.get('domain') != 'synthetic_test' and status != 'INVALID':status = 'UNKNOWN'
    return {'status':status,'violations':bad,'obligations':gaps,'plan_check':validation,'kernel_exit_check':exit_check,'issue_order':order,'waits':waits,
            'inputs':[digest(x) for x in (p,q,c,ctx)],'execution_allowed':False}


def span_prefix(reference, program):
    return 'rv-shadow-source:'+digest([reference['IR_digest'],digest(program)])+':'


def source_tag(prefix, program, i, plan):
    tag = prefix + str(i)
    if plan and plan.get('load_tr'):
        import json
        from .rv_descriptor_check import VERSION, spare
        t = program['tasks'][i]
        fields = [t['name'], t['origin'], json.dumps(t['iteration'], separators=(',',':')),
                  VERSION+':'+str(spare(program['projection']['descriptor_pool']))]
        if any('|' in field or not field for field in fields):
            raise ValueError('invalid source tag')
        tag += '|' + '|'.join(fields)
    return tag


def read_schedule(module, reference, program, plan=None):
    """Read registered source tags on actual nodes; no names/ordinal guessing."""
    from tvm import ir
    facts = storage.read_ir(module)
    f = next(iter(module.functions.values()))
    names = [t['name'] for t in program['tasks']]; prefix=span_prefix(reference,program)
    source_tasks=[]
    for op in facts['operations']:
        node=f
        for part in op['path']:node=node[part] if type(part) is int else getattr(node,part)
        tag=str(node.span.source_name.name) if node.span else ''
        suffix=tag[len(prefix):].split('|',1)[0] if tag.startswith(prefix) else ''
        if (not suffix.isdecimal() or len(suffix)>3 or int(suffix)>=len(names)
                or tag != source_tag(prefix,program,int(suffix),plan)):
            raise ValueError('source_span_not_bound_to_reference_IR')
        source_tasks.append(names[int(suffix)])
    facts['source_tasks']=source_tasks
    return facts


def routing(facts, names):
    return storage.symbolic_flow(facts, names)


def check_relation(reference, actual, program, q, c, ctx, event_binding):
    """Check real node observations against source provenance and public plan."""
    event_check=check_events(program,q,c,ctx);bad=list(event_check['violations'])
    try:
        names=[t['name'] for t in program['tasks']]; order=actual['source_tasks']
        if order!=event_check['issue_order'] or sorted(order)!=sorted(names):raise ValueError('actual_IR_source_order_or_bijection')
        if actual['parameters']!=reference['parameters'] or actual['attributes']!=reference['attributes']:
            raise ValueError('ABI_or_attributes_changed')
        if actual['allocations']!=reference['allocations']:raise ValueError('allocation_ownership_changed')
        if len(actual['operations'])!=len(reference['operations']):raise ValueError('operation_count')
        for op,n in zip(actual['operations'],order):
            old=reference['operations'][names.index(n)]
            if (op.get('operation','tl.tpu.copy') != old.get('operation','tl.tpu.copy')
                    or op.get('operation','tl.tpu.copy') != program['tasks'][names.index(n)]['operation']
                    or len(op['accesses']) != len(old['accesses'])):
                raise ValueError('source_operation_or_arity_changed')
            if op['iterations']:raise ValueError('not_static_instances')
            # Paths/ordinals legitimately change; actual Buffer owner, all
            # operand geometry and source identity must remain bound.
            for x,y in zip(old['accesses'],op['accesses']):
                if {k:v for k,v in x.items() if k!='path'}!={k:v for k,v in y.items() if k!='path'}:
                    raise ValueError('source_operand_or_slot_changed:'+n)
        if not wire_equal(routing(reference,names),routing(actual,order)):raise ValueError('per_source_value_routing_changed')
        expected={'IR_digest':actual['IR_digest'],'plan_digest':digest(q),'source_tasks':order,'waits':event_check['waits']}
        if not wire_equal(event_binding,expected):raise ValueError('event_boundary_binding_changed')
    except (KeyError,TypeError,ValueError,IndexError) as exc:bad.append(str(exc))
    return {'status':'INVALID' if bad or event_check['status']=='INVALID' else event_check['status'],
            'violations':sorted(set(bad)),'event_check':event_check,
            'inputs':digest([reference,actual,program,q,c,ctx,event_binding]),
            'routing_domain':'synchronous FP16 Copy/Add routing by source identity; asynchronous proof separate',
            'execution_allowed':False}


def check_c(program, code, source_tasks, q, reference_source, *, descriptor_pool=None):
    """Parse each abstract wait and its location, then strict legacy C grammar.

Only a recognized marker is replaced by equal-length whitespace for the old
observer. Positions and original text identity remain available. Unknown code,
missing metadata, wrong registers, or native-log/C disagreement still reject.
"""
    from .rv_c_observation import inspect_c, closing
    from .rv_evidence import raw_sha
    bad=[];observed={};waits=[];recovered=[]
    try:
        source=code['source']
        guard = MIXED_GUARD if any(t['operation']=='tl.tpu.add' for t in program['tasks']) else GUARD
        if not source.startswith(guard):raise ValueError('unconditional_guard_missing')
        if program['scope']['code_id']!='generated-C-sha256:'+raw_sha(source):
            raise ValueError('original_C_identity_mismatch')
        fname=program['tasks'][0]['origin'].split('/')[0]
        sig=re.search(r'\bvoid\s+'+re.escape(fname)+r'\([^)]*\)\s*\{',source)
        if not sig:raise ValueError('function missing')
        begin=sig.end();end=closing(source,begin-1,'{','}')
        pattern=re.compile(r'(?m)^  __tilelang_shadow_wait\((0|[1-9][0-9]*)\);\n')
        masked=re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"',lambda m:' '*len(m[0]),source,flags=re.S)
        matches=list(pattern.finditer(masked))
        if source.count(MARKER)!=len(matches):raise ValueError('unrecognized_marker_syntax')
        if any(not begin<=m.start()<m.end()<=end for m in matches):raise ValueError('marker_outside_kernel')
        projected=pattern.sub(lambda m:' '*len(m[0]),source)
        p=deepcopy(program);p['scope']['code_id']='generated-C-sha256:'+raw_sha(projected)
        if q.get('load_tr'):
            from .rv_descriptor_check import spare
            from .rv_c_observation import _inspect_c
            tr = spare(descriptor_pool)
            if (not tr or guard != MIXED_GUARD or len(source_tasks) != len(p['tasks']) or
                    len(set(source_tasks)) != len(source_tasks)):
                raise ValueError('unbound descriptor mode')
            # Reconstruct the changed destinations from the actual operation
            # directions and marker boundaries, not from the native sidecar.
            regs, requested = {}, {}
            for k, name in enumerate(source_tasks):
                task = p['tasks'][k]
                if [a['space'] for a in task['accesses']] != ['GMEM','LMEM']:
                    continue
                if name in q['load_tr']:
                    regs[task['name']] = tr
                    requested[name] = tr
            if not wire_equal(q['load_tr'],requested):
                raise ValueError('invalid synthetic destination')
            observed = _inspect_c(p,{**code,'source':projected},False,True,regs)
        else:
            observed=inspect_c(p,{**code,'source':projected})
        if observed['structure']!='MATCHED_SUPPORTED_C_STRUCTURE' or observed['violations']:
            raise ValueError('strict_actual_C_rejected')
        if observed['body_waits']:raise ValueError('SDK_body_wait_not_authorized')
        spans=[observed['instances'][t['name']]['span_in_function'] for t in program['tasks']]
        if len(source_tasks)!=len(spans):raise ValueError('source_mapping_count')
        merged=[(lo,'task',i) for i,(lo,hi) in enumerate(spans)]
        for m in matches:
            offset=m.start()-begin
            if any(lo<=offset<hi for lo,hi in spans):raise ValueError('wait_inside_configuration_issue_group')
            prior=[i for i,(lo,hi) in enumerate(spans) if hi<=offset]
            waits.append({'event_id':int(m[1]),'after_nodes':len(prior),
                          'covers':[source_tasks[i] for i in prior]})
            merged.append((offset,'wait',int(m[1])))
        for _,kind,n in sorted(merged):
            if kind=='task':recovered.extend([{'kind':'configure','task':source_tasks[n]}, {'kind':'issue','task':source_tasks[n]}])
            else:recovered.append({'kind':'wait','event_id':n})
        expected=[];prefix=[];expected_waits=[]
        for i,e in enumerate(q['events']):
            if e['kind']=='wait':
                expected.append({'kind':'wait','event_id':i})
                expected_waits.append({'event_id':i,'after_nodes':len(prefix),'covers':list(prefix)})
            else:
                expected.append({'kind':e['kind'],'task':e['task']})
                if e['kind']=='issue':prefix.append(e['task'])
        if q.get('load_tr'):
            pairs, start = {}, 0
            for w in waits:
                stop = w['after_nodes']
                group = p['tasks'][start:stop]
                if len(group) == 2 and group[0]['accesses'][0]['space']=='GMEM' and group[1]['operation']=='tl.tpu.add':
                    pairs[source_tasks[start]] = tr
                elif len(group) != 1:
                    raise ValueError('unresolved configuration pair')
                start = stop
            if not wire_equal(pairs, requested):
                raise ValueError('unjustified load descriptor')
        if recovered!=expected or waits!=expected_waits:raise ValueError('C_event_order_or_wait_boundary')
        # No new helper/ABI/lifecycle changes; wrapper is retained separately.
        def outside(text):
            match=re.search(r'\bvoid\s+'+re.escape(fname)+r'\([^)]*\)\s*\{',text)
            finish=closing(text,match.end()-1,'{','}')
            return text[:match.end()],text[finish:]
        if outside(source.removeprefix(guard))!=outside(reference_source.removeprefix(storage.GUARD)):
            raise ValueError('outside_kernel_changed')
        logs=[e for e in code['events'] if e['kind']=='shadow_wait']
        if [int(e['event_id']) for e in logs]!=[w['event_id'] for w in waits]:raise ValueError('native_log_C_disagreement')
    except (ValueError,KeyError,TypeError,IndexError) as exc:bad.append(str(exc))
    return {'status':'INVALID' if bad else 'VALID_UNDER_CONTRACT','violations':bad,'observation':observed,
            'recovered_events':recovered,'waits':waits,'text_identity':digest(code),
            'SDK_wait_binding':'UNBOUND','execution_allowed':False}
