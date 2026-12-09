# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent configuration-definition and prefix proof for finite Copy.

Never calls the proposer. Actual C tracking consumes text, not producer success
flags or configure_and_use sidecars. Structural tracking alone admits no C.
"""
from copy import deepcopy
from dataclasses import dataclass
from collections import Counter
import json
import re
from .rv_contracts import digest
from .rv_wait_constraints import check_wait_change
from .rv_c_observation import calls, closing, arguments


@dataclass(frozen=True)
class ConfigHoistProof:
    payload: str
    fingerprints: tuple

    def as_dict(self):
        return json.loads(self.payload)

    def is_current(self, *inputs):
        return self.fingerprints == tuple(digest(x) for x in inputs)


def observe_config_definitions(program, source, control_source, control_observation):
    """Track actual per-iteration register definitions against a checked C0.

    Bounded grammar, no arbitrary C interpretation. The control must separately
    pass the existing IR/native observer; callers cannot use this function as
    a code admission API. Extra statements, altered metadata and undefined uses
    are errors even if hashes and producer sidecars were freshly regenerated.
    """
    out = {'status': 'UNKNOWN', 'violations': [], 'uses': [], 'waits': [],
           'execution_allowed': False, 'admission': 'NONE'}
    bad = out['violations']
    try:
        name = program['tasks'][0]['origin'].split('/')[0]
        def parse(text):
            if len(text) > 524288: raise ValueError('C observation bound')
            sig = re.search(r'\bvoid\s+'+re.escape(name)+r'\([^)]*\)\s*\{', text)
            if not sig: raise ValueError('function signature')
            begin = sig.end(); end = closing(text, begin-1, '{', '}')
            body = text[begin:end]
            initializers = {}
            spans = []
            for m in re.finditer(r'__tilelang_tpu_tensor_info\s+(\w+)\s*=\s*\{', body):
                hi = closing(body, m.end()-1, '{', '}')+1
                if m[1] in initializers: raise ValueError('ambiguous metadata declaration')
                initializers[m[1]] = (m.start(), body[m.start():hi])
                spans.append((m.start(), hi))
            loop = re.search(r'for\s*\(int32_t\s+(\w+)\s*=\s*0;\s*\1\s*<\s*(\d+);\s*\+\+\1\)\s*\{', body)
            if len(re.findall(r'\bfor\s*\(',body)) != int(loop is not None): raise ValueError('unsupported loop')
            if loop: spans.append((loop.start(), loop.end()))
            for m in re.finditer(r'tpu_aligned_stride\s*\(', body):
                hi=closing(body,body.index('(',m.start()))+1;spans.append((m.start(),hi))
            cc = calls(body)
            spans += [(c['offset'],c['end']) for c in cc]
            residue=list(body)
            for lo,hi in spans: residue[lo:hi]=' '*(hi-lo)
            if re.sub(r'[\s;{}]','', ''.join(residue)): raise ValueError('unreviewed C statement/control')
            return text[:begin], text[end:], body, initializers, loop, cc
        prefix, suffix, body, md, loop, cc = parse(source)
        cp, cs, cb, cm, cl, control_calls = parse(control_source)
        if prefix != cp or suffix != cs: bad.append('wrapper_or_ABI_changed')
        if (loop.group(0) if loop else None) != (cl.group(0) if cl else None): bad.append('loop_changed')
        if {k:v[1] for k,v in md.items()} != {k:v[1] for k,v in cm.items()}:
            bad.append('metadata_address_stride_dtype_or_iteration_changed')
        # Helper calls remain outside the moved set; no newly evaluated helper.
        helper=lambda b: re.findall(r'tpu_aligned_stride\([^;]+;', b)
        if helper(body)!=helper(cb):bad.append('native_stride_helper_changed')
        # Metadata evaluation also has reaching definitions. In particular,
        # declaring x before a view is insufficient if its stride helper runs
        # only after the view copied x.stride. These are value reads, not DMA.
        stride_writes = {}
        for m in re.finditer(r'tpu_aligned_stride\s*\(', body):
            hi = closing(body, body.index('(', m.start()))+1
            target = re.match(r'tpu_aligned_stride\s*\(\s*&(\w+)\.stride\s*,', body[m.start():hi])
            if not target or target[1] not in md or md[target[1]][0] >= m.start():
                bad.append('stride_output_not_defined')
            elif target[1] in stride_writes:
                bad.append('ambiguous_stride_definition')
            else:
                stride_writes[target[1]] = hi
        for name, (offset, declaration) in md.items():
            for dep, field in re.findall(r'\b(\w+)\.(shape|stride|addr|default_stride)\b', declaration):
                if dep not in md or md[dep][0] >= offset:
                    bad.append('metadata_read_before_definition:'+name+':'+dep)
                if field == 'stride' and dep in stride_writes and stride_writes[dep] >= offset:
                    bad.append('metadata_read_before_stride_definition:'+name+':'+dep)
        if Counter((c['name'],tuple(c['args'])) for c in cc) != Counter((c['name'],tuple(c['args'])) for c in control_calls):
            bad.append('actual_call_multiset_changed')
        lanes=lambda xs:[x for x in xs if x['name']=='rvt_cfg_lanemask']
        if lanes(cc)!=lanes(control_calls):bad.append('lane_mask_setup_changed')
        if loop and cl:
            le=closing(body,loop.end()-1,'{','}');ce=closing(cb,cl.end()-1,'{','}')
            for name in set(md)&set(cm):
                if (loop.end()<=md[name][0]<le)!=(cl.end()<=cm[name][0]<ce):
                    bad.append('metadata_lexical_iteration_scope_changed')
        n = int(loop[2]) if loop else 1
        if not 1 <= n <= 8 or len(program['tasks']) != 2*n: raise ValueError('finite paired tasks required')
        if control_observation['structure'] != 'MATCHED_SUPPORTED_C_STRUCTURE': raise ValueError('unchecked control')
        loop_end = closing(body,loop.end()-1,'{','}') if loop else len(body)
        dynamic = [c for c in cc if not loop or loop.end() <= c['offset'] < loop_end]
        if any(c['name'] not in ('rvt_cfg_lanemask','rvt_tr','rvt_gr','rvt_dma_ld','rvt_dma_st','rvt_sync_i') for c in cc):
            raise ValueError('unsupported actual call')
        current, issued = {}, []
        for iteration in range(n):
            pair = program['tasks'][2*iteration:2*iteration+2]; ordinal=0
            for call_index, c in enumerate(dynamic):
                if c['name'] in ('rvt_tr','rvt_gr'):
                    if len(c['args']) != 7: raise ValueError('descriptor argument format')
                    reg=('TR' if c['name']=='rvt_tr' else 'GR')+c['args'][0]
                    tensor=re.fullmatch(r'(\w+)\.addr', c['args'][3])
                    if not tensor or tensor[1] not in md or md[tensor[1]][0] >= c['offset']:
                        bad.append('metadata_not_defined_before_configuration')
                    current[reg]={'definition':f'{iteration}:cfg{call_index}:{reg}',
                                  'args':c['args'],'offset':c['offset'],'iteration':iteration}
                elif c['name'] in ('rvt_dma_ld','rvt_dma_st'):
                    if ordinal>=2:bad.append('extra_issue');continue
                    t=pair[ordinal];ordinal+=1;expected=control_observation['instances'][t['name']]
                    if c['name']!=expected['call']['name'] or c['args']!=expected['call']['args']:
                        bad.append('issue_order_or_descriptor_changed')
                    for a in expected['operands']:
                        value=current.get(a['register'])
                        ok=value is not None and value['args']==a['descriptor_args'] and value['iteration']==iteration
                        if not ok: bad.append('issue_uses_wrong_configuration_definition:'+t['name']+':'+a['register'])
                        out['uses'].append({'task':t['name'],'iteration':iteration,'register':a['register'],
                                            'definition':value,'matched':ok})
                    issued.append(t['name'])
                elif c['name']=='rvt_sync_i':
                    out['waits'].append({'iteration':iteration,'offset':c['offset'],
                                         'args':c['args'],'covers':list(issued)})
            if ordinal!=2:bad.append('missing_issue')
        out['waits'].append({'site':'wrapper','args':control_observation['wrapper_wait']['args'],
                             'covers':list(issued)})
        if len(out['waits'])!=2*n+1:bad.append('body_or_wrapper_wait_count_changed')
        # Prefix coverage: same two waits after the same issues every iteration.
        for i,w in enumerate(out['waits'][:-1]):
            if w['covers'] != [t['name'] for t in program['tasks'][:i+1]]:
                bad.append('data_wait_position_changed')
        out.update(status='INVALID' if bad else 'STRUCTURALLY_TRACKED_NO_ADMISSION',
                   dynamic_waits=len(out['waits']))
    except (ValueError,KeyError,TypeError,IndexError) as exc:
        bad.append('unsupported_C:'+str(exc));out['status']='INVALID'
    return out


def check_config_hoist(program, control, candidate, contract, context, reference, evidence, basis, control_C=None):
    """Independent exact edit, register reaching definitions and prefix checks."""
    inputs=(program,control,candidate,contract,context,reference,evidence,basis,control_C)
    fingerprints=tuple(digest(x) for x in inputs)
    p,b,q,c,ctx,ref,ev,sem,actual=deepcopy(inputs)
    bad,gaps,definitions=[],[],[]
    validation=None;observation=None;serial=None;exit_relation=None
    def error(rule, **detail):bad.append(dict(rule=rule,**detail))
    try:
        from .rv_config_hoist import commutation_basis, FACTS
        if sem != commutation_basis(p,c,ctx):error('commutation_basis_not_applicable')
        n=len(p['tasks'])//2
        if len(p['tasks'])!=2*n or not 1<=n<=8:raise ValueError('finite paired Copy only')
        if c['kind']!='synthetic':
            from .rv_loop_lowering import copy_loop_geometry, loop_plan
            copy_loop_geometry(p)
            if b!=loop_plan(p):error('control_is_not_M8_complete_wait_plan')
        if {k:v for k,v in b.items() if k!='events'}!={k:v for k,v in q.items() if k!='events'}:
            error('binding_address_resource_or_dependency_changed')
        if len(b['events'])!=6*n+1 or len(q['events'])!=6*n+1:
            error('event_count_changed')
        else:
            # Independent specification: not a call to the proposal editor.
            for i in range(n):
                j=6*i;pair=p['tasks'][2*i:2*i+2]
                block=b['events'][j:j+6]
                for k,kind in enumerate(('configure','issue','wait','configure','issue','wait')):
                    if block[k].get('kind')!=kind:error('invalid_control_shape',iteration=i)
                if any(block[k].get('task')!=pair[k//3]['name'] for k in (0,1,3,4)):
                    error('control_task_identity',iteration=i)
                for k,old_index in enumerate((0,1,3,2,4,5)):
                    if q['events'][j+k]!=block[old_index]:error('not_same_iteration_store_config_swap',event=j+k,iteration=i)
            if q['events'][-1]!=b['events'][-1] or b['events'][-1].get('site')!='wrapper':
                error('wrapper_drain_changed')
        validation=check_wait_change(p,b,q,c,ctx,ref,ev).as_dict()
        bad += validation['violations']
        # The generic body-edit UNKNOWN is refined here, not erased globally.
        # Whole-kernel obligations remain in validation, distinct from this
        # local commutation proof. Explicit prefix violations always dominate.
        for field in FACTS:
            value=sem['facts'][field]
            if value is False:error('commutation_conflict:'+field)
            elif value is not True:
                # Explanatory object obligations never discharge a fact. The
                # whole basis is checked above, so caller-supplied ownership
                # labels cannot make an unreviewed relationship applicable.
                detail=sem.get('unresolved_relations',{}).get(field,{})
                gaps.append({'rule':'commutation_unknown:'+field, **detail})
        if any(t['unknown'] for t in p['tasks']):gaps.append({'rule':'unknown_task_effects_cross_wait'})
        current={};tasks={t['name']:t for t in p['tasks']}
        for i,e in enumerate(q['events']):
            if e.get('kind')=='configure' and e.get('task') in tasks:
                t=tasks[e['task']]
                for state in t['states']:
                    if state['mode']&2:
                        current[state['storage']]={'task':t['name'],'iteration':t['iteration'],
                            'definition':digest([t['name'],state,t['source']]),'event':i}
            elif e.get('kind')=='issue' and e.get('task') in tasks:
                t=tasks[e['task']]
                for state in t['states']:
                    value=current.get(state['storage'])
                    definitions.append({'issue':t['name'],'event':i,'iteration':t['iteration'],
                                        'state':state['storage'],'definition':value})
                    if not value or value['task']!=t['name']:error('wrong_reaching_configuration',event=i,task=t['name'],state=state['storage'])
        if c['kind']!='synthetic':
            if actual is None:gaps.append({'rule':'actual_C0_control_missing'})
            else:
                from .rv_wait_elision_check import _control
                inspected,_=_control(actual)
                if actual['program']!=p or actual['plan']!=b or actual['reference']!=ref:
                    error('actual_C0_control_identity_changed')
                observation=observe_config_definitions(p,actual['candidate']['candidate_source'],
                    actual['candidate']['candidate_source'],inspected['actual_observation'])
                if observation['status']!='STRUCTURALLY_TRACKED_NO_ADMISSION':error('C0_configuration_observation',details=observation)
        elif ctx.get('domain')!='synthetic_test':error('synthetic_used_as_real')
        # Check each prefix with the old serial issue-completion requirement
        # retained: early configure does not grant an earlier issue.
        from .rv_plan_verify import verify_plan
        serial_ctx=deepcopy(ctx);serial_ctx['verification_goal']['serial_original_storage']=True
        serial=verify_plan(p,q,c,serial_ctx).as_dict()
        for row in serial['violations']:
            if row not in bad:bad.append(row)
        for row in serial['obligations']:
            if row['rule'] in ('configuration_overwritten_in_flight','serial_scope_predecessor_not_complete'):
                gaps.append(row)
        before=validation['serial_control']
        final=lambda result:next((e for e in result['lifecycle_events'] if e['kind']=='final_reservations'),None)
        if final(before) is None or final(serial) is None:error('missing_final_reservation_record')
        # Local equivalence is not inferred from two UNKNOWN statuses. Compare
        # concrete rights/value flow and the retained per-field obligations.
        for key in ('value_flow','resource_limits','derived_serial_demand','original_order_preserved'):
            if before[key]!=serial[key]:error('changed_exit_or_value_relation:'+key)
        if final(before)!=final(serial):error('changed_final_inflight_rights')
        a,z=before.get('host_handoff'),serial.get('host_handoff')
        if not a or not z:error('missing_host_handoff')
        else:
            for key in ('outputs','host_status','execution_allowed','full_chain_ready'):
                if a[key]!=z[key]:error('changed_host_obligation:'+key)
        # Adding event locations to diagnostics is reporting only; do not drop
        # rule, task, region, missing-right, or evidence content in this check.
        obligations=lambda v:[{k:x for k,x in row.items() if k!='event_index'} for row in v['obligations']]
        if obligations(before)!=obligations(serial):gaps.append({'rule':'prefix_obligations_changed','before':before['obligations'],'after':serial['obligations']})
        old_peak=before['structural_metrics']['peak_in_flight_tasks']
        peak=serial['structural_metrics']['peak_in_flight_tasks']
        if peak!=old_peak or peak!=1:error('serial_inflight_bound_changed',before=old_peak,after=peak)
        exit_relation={'same_final_rights':final(before)==final(serial),
                       'same_value_flow':before['value_flow']==serial['value_flow'],
                       'before_peak_inflight':old_peak,'after_peak_inflight':peak,
                       'unchanged_unknowns':obligations(before)==obligations(serial),
                       'host_obligations_retained':bool(a and z and a['outputs']==z['outputs'])}
    except (ValueError,KeyError,TypeError,IndexError) as exc:
        error('unsupported_or_invalid_input',detail=str(exc))
    status='INVALID' if bad else 'UNKNOWN' if gaps else ('PROVED_RELATIVE_SYNTHETIC' if c['kind']=='synthetic' else 'PROVED_RELATIVE_MODEL')
    data={'rule':'rv-copy-config-hoist-analysis-v1','status':status,'violations':bad,'obligations':gaps,
          'configuration_uses':definitions,'prefix_validation':validation,'actual_control_C':observation,
          'kernel_status':serial['status'] if serial else 'UNKNOWN',
          'serial_prefix_validation':serial,'exit_relation':exit_relation,
          'host_status':'UNPROVEN','execution_allowed':False,'automatic_application_allowed':False,
          'hardware_allowed':False,'analysis_only':True,'native_lowering_admitted':False,
          'candidate_source':None,'fingerprints':fingerprints}
    return ConfigHoistProof(json.dumps(data,sort_keys=True),fingerprints)
