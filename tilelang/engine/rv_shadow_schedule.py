# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Explicit offline public-event consumer for materialized full Copy/Add storage.

There is no scheduler here. Only the supplied, independently validated event
order is consumed. The new artifact has no SDK wait implementation or permit.
"""
from copy import deepcopy
from .rv_contracts import digest, known
from . import rv_shadow_schedule_check as check


def reorder(module, program, plan):
    from tvm import tir, ir
    from .rv_shadow_check import read_ir
    reference=read_ir(module)
    gv,f=next(iter(module.functions.items()))
    if any(str(k).startswith('tilelang.tpu.lmem.') for k in f.attrs.keys()):
        raise ValueError('event transformation requires unaddressed storage IR')
    names=[t['name'] for t in program['tasks']];calls={}
    prefix=check.span_prefix(reference,program)
    for i,(n,op) in enumerate(zip(names,reference['operations'])):
        node=f
        for part in op['path']:node=node[part] if type(part) is int else getattr(node,part)
        span=ir.Span(ir.SourceName(check.source_tag(prefix,program,i,plan)),1,1,1,1)
        calls[n]=tir.Evaluate(tir.Call(node.dtype,node.op,node.args,span))
    ordered=[calls[e['task']] for e in plan['events'] if e['kind']=='issue']
    def replace(node):
        if isinstance(node,tir.Allocate):
            return tir.Allocate(node.buffer_var,node.dtype,node.extents,node.condition,replace(node.body),node.annotations,node.span)
        if isinstance(node,tir.DeclBuffer):return tir.DeclBuffer(node.buffer,replace(node.body),node.span)
        if not isinstance(node,tir.SeqStmt) or not all(isinstance(x,tir.Evaluate) for x in node.seq):
            raise ValueError('only canonical materialized storage prefix and Copy sequence')
        return tir.SeqStmt(ordered)
    return ir.IRModule({gv:f.with_body(replace(f.body))},attrs=module.attrs)


def native_events(p,q,span_stem=None):
    """Serialize bounded source identities and exact boundaries, no scheduling."""
    import json
    tasks={t['name']:(i,t) for i,t in enumerate(p['tasks'])};result=[];issued=[];node=0
    for i,e in enumerate(q['events']):
        if e['kind']=='wait':
            result.append({'kind':'wait','event_id':str(i),'node_index':str(node),
                           'coverage':'all_prior_tasks','covers':','.join(map(str,sorted(issued)))})
        else:
            ordinal,t=tasks[e['task']]
            result.append({'kind':e['kind'],'task':t['name'],'origin':t['origin'],
                           'iteration':json.dumps(t['iteration'],separators=(',',':')),
                           'source_ordinal':str(ordinal),'node_index':str(node)})
            if q.get('load_tr'):
                from .rv_descriptor_check import spare, VERSION
                slot = spare(p['projection']['descriptor_pool'])
                load = t['operation']=='tl.tpu.copy' and t['accesses'][0]['space']=='GMEM'
                result[-1].update(pool=VERSION+':'+str(slot), span=check.source_tag(span_stem,p,ordinal,q),
                                  load_tr=str(q['load_tr'].get(t['name'], 9 if load else 0)))
            if e['kind']=='issue':issued.append(ordinal);node+=1
    return result


def source_calls(module,facts,program):
    f=next(iter(module.functions.values()));table={}
    for name,op in zip(facts['source_tasks'],facts['operations']):
        node=f
        for part in op['path']:node=node[part] if type(part) is int else getattr(node,part)
        table[name]=node
    return [table[t['name']] for t in program['tasks']]


def preview_safely(analysis,original_source,before,after,original_module,target,spec,source_identity=None, *, _trial=None, _capture=None):
    """Default-off lower boundary; ordinary kernel_source is never replaced."""
    out={'kind':'RV_SHADOW_SCHEDULE_TEXT_UNBOUND_V1','status':'SHADOW_SCHEDULE_REJECTED',
         'shadow_event_order_applied':False,'shadow_schedule_text_generated':False,
         'production_schedule_applied':False,'real_backend_admission':'UNKNOWN','SDK_wait_binding':'UNBOUND',
         'execution_allowed':False,'board_allowed':False,'automatic_application_allowed':False,'H':0,
         'counts':{'requests_consumed':0,'events_validated':0,'IR_reordered':0,'addresses_rechecked':0,
                   'native_texts':0,'independent_C_checks':0},'diagnostics':[]}
    try:
        import tvm
        from . import rv_shadow_storage as storage
        from . import rv_shadow_check as sv
        from .tpu_rv_effects import explain
        from .phase import AssignTPUAddresses
        if not isinstance(spec,dict) or set(spec)-{'program','plan','contract','context','requirements','placement'}:
            raise ValueError('event specification schema; no proof/permission flags')
        p,q,c,ctx=(spec[k] for k in ('program','plan','contract','context'))
        mixed = any(t['operation'] == 'tl.tpu.add' for t in p['tasks'])
        if mixed:
            out['kind'] = 'RV_MIXED_SHADOW_TEXT_UNBOUND_V1'
            from .rv_mixed_check import check_projection
            check_projection(analysis['lifecycle'], p, c, ctx)
        out['event_check']=check.check_events(p,q,c,ctx)
        if out['event_check']['status']!='VALID_UNDER_CONTRACT' or ctx['domain']!='synthetic_test' or c['kind']!='synthetic':
            raise ValueError('only explicit, independently valid synthetic events enter this outlet')
        out['counts']['events_validated']=len(q['events'])
        # Consume live compiler modules through M23/M22, not a saved verdict.
        live = []
        reference=storage.preview_safely(analysis,original_source,before,after,original_module,target,spec,
                                         source_identity, _unaddressed=None if mixed else live)
        out['storage_reference']=reference
        if mixed and reference.get('candidate_rebinding', {}).get('validation', {}).get('status') not in (
                None, 'VALID_UNDER_CONTRACT'):
            raise ValueError('original order native allocation failed plan revalidation')
        if reference['status']!='SHADOW_STORAGE_OBSERVED':raise ValueError('live M23 storage/request checks failed')
        out['counts']['requests_consumed']=1
        # Loading TVM JSON can permute Map nodes on the next save. Copy
        # spans bind the original live materialization. Mixed receipts have
        # their own, separately checked reference_IR for the round trip.
        if mixed:
            base=tvm.ir.load_json(reference['shadow_before_address'])
        else:
            base, = live
            if tvm.ir.save_json(base) != reference['shadow_before_address']:
                raise ValueError('live unaddressed Copy module changed')
        baseline=sv.read_ir(base)
        if mixed:
            out['reference_IR'] = tvm.ir.save_json(base)
        # Re-read materialized nodes before any schedule transformation.
        live_check,_,_=sv.check_ir(before,base,analysis['lifecycle'],analysis['allocation_use_index'],
                                  spec['requirements'],reference['provenance'])
        if live_check['status']=='INVALID':raise ValueError('materialized source IR/provenance mismatch')
        immutable=digest([p,q,c,ctx,spec,reference])
        scheduled=reorder(base,p,q)
        out['counts']['IR_reordered']=1
        out['shadow_event_order_applied']=True
        out.update(schedule_before_address=tvm.ir.save_json(scheduled),schedule_before_text=scheduled.script())
        facts=check.read_schedule(scheduled,baseline,p,q)
        binding={'IR_digest':facts['IR_digest'],'plan_digest':digest(q),'source_tasks':facts['source_tasks'],
                 'waits':deepcopy(out['event_check']['waits'])}
        relation=check.check_relation(baseline,facts,p,q,c,ctx,binding)
        out.update(reference_facts=baseline,scheduled_facts=facts,event_binding=binding,IR_check=relation,
                   schedule_before_address=tvm.ir.save_json(scheduled),schedule_before_text=scheduled.script())
        out['counts']['IR_reordered']=1
        if relation['status']!='VALID_UNDER_CONTRACT':raise ValueError('independent reordered IR check failed')
        out['shadow_event_order_applied']=True
        with tvm.transform.PassContext(config={'tl.AddressAssignEmitProblem':True,'tl.AddressAssignAnalysisOnly':True}):
            problem_ir=AssignTPUAddresses(scheduled,target)
        problem=storage._problem(problem_ir)
        with tvm.transform.PassContext(config={'tl.AddressAssignEmitProblem':True}):
            assigned=AssignTPUAddresses(scheduled,target)
        limits=reference['resource_conditions']['offline_limits'];owners=live_check['slot_to_owner']
        addresses=storage._addresses(assigned,problem)
        initial_check=sv.check_addresses(problem,addresses,facts,owners,limits)
        out.update(native_problem=problem,default_addresses=addresses,default_address_check=initial_check)
        if mixed:
            out['placement_witness'] = dict(problem=tvm.ir.save_json(problem_ir),
                                            greedy=tvm.ir.save_json(assigned))
        if initial_check['status']=='INVALID':
            addresses=storage.reserve_separately(problem,limits)
            out['reservation_check']=sv.check_addresses(problem,addresses,facts,owners,limits)
            if out['reservation_check']['status']=='INVALID':raise ValueError('conservative reservation cannot fit')
            with tvm.transform.PassContext(config={'tl.AddressAssignEmitProblem':True,'tl.AddressAssignPolicy':'replay',
                   'tl.AddressAssignReplayAddresses':','.join(map(str,addresses))}):assigned=AssignTPUAddresses(scheduled,target)
        if _trial is not None:
            from .rv_address_feedback_check import verify
            study, options, rank = _trial
            if not mixed or not q.get('load_tr') or type(rank) is not int or rank < 0:
                raise ValueError('address experiment requires V2')
            addresses = verify(study,options,problem,addresses,limits,facts,q)[rank]
            if sv.check_addresses(problem,addresses,facts,owners,limits)['status']!='VALID_UNDER_CONTRACT':
                raise ValueError('address trial geometry')
            out['address_trial'] = dict(study=digest(study),rank=rank)
            with tvm.transform.PassContext(config={'tl.AddressAssignEmitProblem':True,
                    'tl.AddressAssignPolicy':'replay',
                    'tl.AddressAssignReplayAddresses':','.join(map(str,addresses))}):
                assigned = AssignTPUAddresses(scheduled,target)
        actual_check=sv.check_native(assigned,owners,limits)
        out['address_check']=actual_check
        if actual_check['status']=='INVALID' or actual_check['actual_addresses']!=addresses:raise ValueError('actual native reservation rejected')
        allocated=check.read_schedule(assigned,baseline,p,q)
        # Refresh only addresses/geometry from this native result, not candidate
        # first-fit assumptions. Original program/order/dependencies stay fixed.
        rebound=storage.rebound_copy(q,spec['requirements']);by_binding={}
        for use in spec['requirements']['uses']:
            owner=owners[use['slot']];bid=q['bindings'][use['task']][use['operand']]
            n=deepcopy(reference['candidate_rebinding']['actual_native_by_binding'][bid])
            n.update(address=addresses[owner],bytes_per_lane=problem['buffers'][owner]['size'],
                     alignment=problem['alignment'],bank_bytes=problem['bank_size'],bank_count=problem['bank_count'])
            if mixed:
                start, width = n['address'], n['bank_bytes']
                banks = list(range(start // width, (start+n['bytes_per_lane']-1) // width + 1))
                n['banks_touched_per_lane_envelope'] = banks
                rebound['allocations'][bid]['native']['banks_touched_per_lane_envelope'] = list(banks)
            by_binding[bid]=n
            for k in ('address','bytes_per_lane','lanes','alignment','bank_bytes','bank_count','layout','padding','envelope'):
                rebound['allocations'][bid]['native'][k]=deepcopy(n[k])
        checked=check.check_events(p,rebound,c,ctx)
        out.update(rebound_plan=rebound,rebound_check=checked,actual_native_by_binding=by_binding,
                   actual_addresses=addresses,allocation_limits=limits,allocated_facts=allocated,
                   schedule_after_address=tvm.ir.save_json(assigned),schedule_after_text=assigned.script())
        out['counts']['addresses_rechecked']=1
        if checked['status']!='VALID_UNDER_CONTRACT':raise ValueError('actual native binding no longer valid under synthetic contract')
        final_binding={'IR_digest':allocated['IR_digest'],'plan_digest':digest(rebound),'source_tasks':allocated['source_tasks'],
                       'waits':deepcopy(checked['waits'])}
        out['allocated_event_binding']=final_binding
        out['allocated_IR_check']=check.check_relation(baseline,allocated,p,rebound,c,ctx,final_binding)
        if out['allocated_IR_check']['status']!='VALID_UNDER_CONTRACT':raise ValueError('allocated schedule relation changed')
        descriptor=native_events(p,rebound,check.span_prefix(baseline,p))
        outlet = 'tilelang_rv_mixed_shadow_v1' if mixed else 'tilelang_rv_shadow_schedule'
        if mixed and rebound.get('load_tr'):
            outlet = 'tilelang_rv_mixed_shadow_v2'
            out.update(kind='RV_MIXED_SHADOW_TEXT_UNBOUND_V2', synthetic_only=True,
                       descriptor_ownership='UNKNOWN')
        native=tvm._ffi.get_global_func('target.describe.' + outlet)(
            assigned,target,tvm.runtime.convert(descriptor),tvm.runtime.convert(source_calls(assigned,allocated,p)))
        source=str(native['source']);out['counts']['native_texts']=1
        out.update(schedule_source=source,shadow_schedule_text_generated=True,native_descriptor=descriptor)
        scope={**analysis['lifecycle']['scope'],'code_id':'generated-C-sha256:'+__import__('hashlib').sha256(source.encode()).hexdigest()}
        observed=explain(scheduled,assigned,native['events'],scheduled,scope)
        code={'source':source,'events':observed['emission_events'],'format':'rv-copy-add-C-v1'}
        out['schedule_analysis']=observed
        result=check.check_c(observed['lifecycle'],code,allocated['source_tasks'],rebound,reference['shadow_source'],
                             descriptor_pool=ctx.get('descriptor_pool'))
        out.update(schedule_source=source,schedule_analysis=observed,native_descriptor=descriptor,C_check=result)
        if result['status']=='INVALID':raise ValueError('independent actual schedule C rejected')
        # Cross-check the post-codegen native geometry against the pre-codegen
        # pass geometry used for plan admission; neither side is authoritative alone.
        for name,t in zip(allocated['source_tasks'],observed['lifecycle']['tasks']):
            for i,a in enumerate(t['accesses']):
                if a['space']!='LMEM':continue
                bid=rebound['bindings'][name][i];n=a['native']
                if any(n[k]!=by_binding[bid][k] for k in ('address','bytes_per_lane','alignment','bank_bytes','bank_count','envelope')):
                    raise ValueError('native emission/allocator geometry disagreement')
        out['counts']['independent_C_checks']=1
        if _capture is not None:
            _capture(assigned)
        if digest([p,q,c,ctx,spec,reference])!=immutable:raise ValueError('input mutation')
        out.update(status='SHADOW_SCHEDULE_OBSERVED',shadow_schedule_text_generated=True,
                   abstract_waits=len(checked['waits']),text_wait_markers=len(result['waits']),wrapper_SDK_calls=1,
                   source_identity=deepcopy(source_identity),source_inputs=digest([analysis['lifecycle'],spec]))
    except Exception as exc:
        out['diagnostics'].append(type(exc).__name__+': '+str(exc))
    return deepcopy(out)
