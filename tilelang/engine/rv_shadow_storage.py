# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Explicit offline storage materialization. Never applied to kernel_source.

Consume M22 use selectors, not an asynchronous event order. Native AddressAssign
exports current geometry; its existing replay entry validates any conservative
reservation required beyond serial liveness. No C text is rearranged.
"""
from copy import deepcopy
from .rv_contracts import digest, known
from .rv_mapping_types import wire_equal
from .rv_shadow_check import GUARD


def materialize(before, source_program, index, request):
    from tvm import tir, ir, arith
    from .tpu_rv_effects import resolve_storage_site
    from .rv_shadow_check import read_ir
    facts=read_ir(before)  # scope rejection, not a proof of transformed output
    if facts['IR_digest']!=index['stages']['before_address']['ir_digest']:
        raise ValueError('before-address module changed')
    gv,func=next(iter(before.functions.items()))
    if len(facts['operations'])!=len(source_program['tasks']):
        raise ValueError('source task/IR count mismatch')
    buffers={};slots=request['slots']
    if not 1<=len(slots)<=16:raise ValueError('bounded slot count')
    reserved={p.name for p in func.params}
    for i,s in enumerate(slots):
        template=s['allocation_templates']['before_address']
        shape=[int(x) for x in template['shape']]
        if len(shape)!=2 or min(shape)<=0 or template['dtype']!='float16':
            raise ValueError('static FP16 rank2 template required')
        name='rv_shadow_slot'+str(i)
        while name in reserved:name+='_'
        reserved.add(name)
        var=tir.Var(name,ir.PointerType(ir.PrimType('float16'),template['scope']))
        buffers[s['id']]=tir.decl_buffer(shape,'float16',name=name,data=var)
    uses={(u['task'],u['operand']):u for u in request['uses']}
    statements=[];links=[];analyzer=arith.Analyzer()
    for ordinal,t in enumerate(source_program['tasks']):
        anchor=index['task_uses'][t['name']][0]['sites']['before_address']
        call=resolve_storage_site(before,index,'before_address',anchor,'call_path')
        substitutions={}
        for it in anchor['iteration_bindings']:
            node=func
            for step in it['loop_path']:node=node[step] if type(step) is int else getattr(node,step)
            if not isinstance(node,tir.For) or not isinstance(node.min,tir.IntImm):
                raise ValueError('finite loop selector changed')
            substitutions[node.loop_var]=tir.IntImm(node.loop_var.dtype,int(node.min)+it['ordinal'])
        args=[call.args[0]];bound=[]
        for i,region in enumerate(call.args[1:]):
            load=region.args[0]
            # Revalidate every selector against its actual Buffer/Allocate.
            actual=resolve_storage_site(before,index,'before_address',
                                         index['task_uses'][t['name']][i]['sites']['before_address'])
            if not actual.same_as(load):raise ValueError('operand selector changed')
            b=load.buffer
            if b.scope()!='global':
                sid=uses[t['name'],i]['slot'];b=buffers[sid]
                bound.append({'operand':i,'slot':sid})
            indices=[analyzer.simplify(tir.stmt_functor.substitute(x,substitutions)) for x in load.indices]
            new_load=tir.BufferLoad(b,indices)
            tail=[analyzer.simplify(tir.stmt_functor.substitute(x,substitutions)) for x in region.args[1:]]
            args.append(tir.Call(region.dtype,region.op,[new_load]+tail))
        statements.append(tir.Evaluate(tir.Call(call.dtype,call.op,args)))
        links.append({'source_task':t['name'],'source_origin':t['origin'],
                      'source_iteration':deepcopy(t['iteration']),'shadow_ordinal':ordinal,'bindings':bound})
    body=tir.SeqStmt(statements)
    for s in reversed(slots):
        b=buffers[s['id']]
        body=tir.Allocate(b.data,b.dtype,b.shape,tir.const(True,'bool'),tir.DeclBuffer(b,body))
    shadow=ir.IRModule({gv:func.with_body(body)},attrs=before.attrs)
    provenance={'inputs':[facts['IR_digest'],digest(source_program),digest(index),digest(request)],
                'allocations':[{'slot':s['id'],'shadow_owner':i} for i,s in enumerate(slots)],'operations':links}
    return shadow,provenance


def _problem(module):
    f=next(iter(module.functions.values()));attrs=f.attrs;p='tilelang.tpu.lmem.problem.'
    result={k:int(attrs[p+k]) for k in ('capacity','alignment','bank_count','bank_size','buffer_count')}
    result['buffers']=[{'name':str(attrs[p+'buffer.'+str(i)+'.name']),
                        **{k:int(attrs[p+'buffer.'+str(i)+'.'+k]) for k in ('size','start','end')}}
                       for i in range(result['buffer_count'])]
    return result


def _addresses(module,problem):
    f=next(iter(module.functions.values()))
    return [int(f.attrs['tilelang.tpu.lmem.address.'+b['name']]) for b in problem['buffers']]


def rebound_copy(plan, request):
    """Detach unused, pre-allocation bookkeeping only on the measured copy.

    A stale, unreferenced address would otherwise count as a third physical
    slot after the allocator moves both live versions. Keep it in the request.
    """
    measured = deepcopy(plan)
    referenced = {bid for operands in plan['bindings'].values() for bid in operands}
    for unused in request['unused_local_entries']:
        bid = unused['binding']
        if bid in referenced or not wire_equal(measured['allocations'][bid], unused['allocation']):
            raise ValueError('invalid unused binding receipt')
        del measured['allocations'][bid]
    return measured


def reserve_separately(problem,limits):
    """Small conservative reservation, not an address optimization framework."""
    current=0;addresses=[];align=problem['alignment']
    for b in problem['buffers']:
        current=(current+align-1)//align*align
        for lo,hi in sorted(limits['reserved']):
            if current < hi and lo < current+b['size']:current=(hi+align-1)//align*align
        addresses.append(current);current+=b['size']
    return addresses


def preview_safely(analysis, original_source, before, after, original_module, target, spec, source_identity=None,
                   *, _unaddressed=None):
    """Default-off lower boundary. Return only detached observation artifacts."""
    out={'status':'SHADOW_REJECTED','production_applied':False,'async_schedule_applied':False,
         'H':0,'execution_allowed':False,'board_allowed':False,'automatic_application_allowed':False,
         'counts':{'requests_consumed':0,'shadow_IR_constructed':0,'native_allocated':0,'C_observed':0},
         'diagnostics':[]}
    try:
        import tvm
        from .tpu_rv_effects import allocation_use_index, explain
        from .rv_storage_requirements import check_storage_requirements
        from .rv_shadow_check import read_ir,check_ir,check_addresses,check_native,check_c,check_entry
        from .phase import AssignTPUAddresses
        from .rv_plan_verify import verify_plan
        from .rv_backend_mapping import preview_safely as mapping
        if not isinstance(spec,dict) or set(spec)-{'program','plan','contract','context','requirements','placement'}:
            raise ValueError('shadow specification schema; no proof/application flags')
        p,q,c,ctx,request=(spec[k] for k in ('program','plan','contract','context','requirements'))
        real=analysis['lifecycle']
        out['entry_check']=check_entry(original_module)
        if out['entry_check']['status']=='INVALID':
            raise ValueError('single-core input entry not bound')
        index=allocation_use_index(original_module,before,after,real)
        if not wire_equal(index,analysis['allocation_use_index']):raise ValueError('live IR index changed')
        checked=check_storage_requirements(p,q,c,ctx,index,real,request)
        out['request_check']=checked
        if checked['structural_status']!='MATCHED_REQUIREMENTS' or checked['status']=='INVALID':
            raise ValueError('storage request not consistent with live input')
        out['counts']['requests_consumed']=1
        source_digest=digest([tvm.ir.save_json(before),p,q,c,ctx,index,request])
        shadow,provenance=materialize(before,real,index,request)
        out.update(shadow_before_address=tvm.ir.save_json(shadow),shadow_before_text=shadow.script(),provenance=provenance,
                   source_identity=deepcopy(source_identity),source_inputs=source_digest)
        out['counts']['shadow_IR_constructed']=1
        ir_check,old_facts,new_facts=check_ir(before,shadow,real,index,request,provenance)
        out.update(storage_check=ir_check,original_facts=old_facts,shadow_facts=new_facts)
        if ir_check['status']=='INVALID':raise ValueError('independent shadow IR check failed')
        # All options are local PassContexts; the ordinary compilation has
        # already completed. No attribute or allocator shared state is mutated.
        with tvm.transform.PassContext(config={'tl.AddressAssignEmitProblem':True,'tl.AddressAssignAnalysisOnly':True}):
            problem_ir=AssignTPUAddresses(shadow,target)
        problem=_problem(problem_ir)
        with tvm.transform.PassContext(config={'tl.AddressAssignEmitProblem':True}):
            greedy=AssignTPUAddresses(shadow,target)
        placement=spec.get('placement',{})
        if set(placement)-{'budget','reserved'}:raise ValueError('unknown reservation option')
        resources=ctx['resources'];budget=known(resources['budget_per_lane'],c)
        reserved=known(resources['reserved_per_lane'],c)
        budget=min(problem['capacity'],budget if type(budget) is int else problem['capacity'])
        reserved=deepcopy(reserved) if isinstance(reserved,list) else []
        if 'budget' in placement:
            if type(placement['budget']) is not int or not 0<placement['budget']<=budget:raise ValueError('budget may only be tightened')
            budget=placement['budget']
        reserved+=deepcopy(placement.get('reserved',[]))
        limits={'budget':budget,'reserved':reserved}
        out['resource_conditions']={'original':deepcopy(resources),'offline_limits':limits,
            'real_reserved_regions':'UNKNOWN','real_command_credits':'UNKNOWN',
            'note':'native geometry/reservation is not a real resource contract'}
        addresses=_addresses(greedy,problem)
        greedy_check=check_addresses(problem,addresses,new_facts,ir_check['slot_to_owner'],limits)
        out.update(native_problem=problem,greedy_addresses=addresses,greedy_check=greedy_check)
        if any(t['operation']=='tl.tpu.add' for t in real['tasks']):
            out['placement_witness'] = dict(problem=tvm.ir.save_json(problem_ir),
                                            greedy=tvm.ir.save_json(greedy),
                                            input=tvm.ir.save_json(before))
        assigned=greedy
        if greedy_check['status']=='INVALID':
            addresses=reserve_separately(problem,limits)
            reservation_check=check_addresses(problem,addresses,new_facts,ir_check['slot_to_owner'],limits)
            out.update(reservation_addresses=addresses,reservation_check=reservation_check)
            if reservation_check['status']=='INVALID':raise ValueError('insufficient or invalid conservative storage reservation')
            with tvm.transform.PassContext(config={'tl.AddressAssignEmitProblem':True,'tl.AddressAssignPolicy':'replay',
                                                   'tl.AddressAssignReplayAddresses':','.join(map(str,addresses))}):
                assigned=AssignTPUAddresses(shadow,target)
        actual=_addresses(assigned,problem)
        address_check=check_native(assigned,ir_check['slot_to_owner'],limits)
        out.update(shadow_after_address=tvm.ir.save_json(assigned),shadow_after_text=assigned.script(),
                   actual_addresses=actual,address_check=address_check,
                   reservation_bytes=sum(x['size'] for x in problem['buffers']))
        if actual!=addresses or address_check['status']=='INVALID':raise ValueError('native replay did not supply checked addresses')
        out['counts']['native_allocated']=1
        final_ir_check,_,allocated_facts=check_ir(before,assigned,real,index,request,provenance)
        out['allocated_storage_check']=final_ir_check
        out['allocated_facts']=allocated_facts
        if final_ir_check['status']=='INVALID':raise ValueError('allocated IR differs semantically')
        native=tvm._ffi.get_global_func('target.build.tilelang_tpu_explain')(assigned,target)
        source=GUARD+str(native['source'])
        scope={**real['scope'],'code_id':'generated-C-sha256:'+__import__('hashlib').sha256(source.encode()).hexdigest()}
        observed=explain(shadow,assigned,native['events'],shadow,scope)
        code={'source':source,'events':observed['emission_events'],'format':'rv-copy-add-C-v1'}
        old_code={'source':original_source,'events':analysis['emission_events'],'format':'rv-copy-add-C-v1'}
        c_relation=check_c(real,old_code,observed['lifecycle'],code)
        out['C_relation_check']=c_relation
        if c_relation['status']=='INVALID':
            raise ValueError('independent actual C relation check failed')
        c_check=c_relation['shadow']
        observed['mapping_preview']=mapping(observed,source,source_identity)
        out.update(shadow_source=source,shadow_analysis=observed,C_check=c_check,
                   C_sequence_preserved=True,wrapper_waits=1,body_waits=0)
        out['counts']['C_observed']=1
        # Rebind a COPY of the original asynchronous candidate to measured
        # geometry. Its order is only rechecked, never used by materialize().
        rebound=rebound_copy(q,request);binding_native={}
        shadow_tasks=observed['lifecycle']['tasks']
        for t,new_t in zip(real['tasks'],shadow_tasks):
            for i,a in enumerate(t['accesses']):
                if a['space']!='LMEM':continue
                bid=q['bindings'][t['name']][i];actual_native=new_t['accesses'][i]['native']
                previous=binding_native.setdefault(bid,deepcopy(actual_native))
                if previous!=actual_native:raise ValueError('one binding points at multiple native objects')
        for bid,native in binding_native.items():
            if any(t['operation']=='tl.tpu.add' for t in real['tasks']):
                rebound['allocations'][bid]['native']['banks_touched_per_lane_envelope'] = deepcopy(
                    native['banks_touched_per_lane_envelope'])
            # Source logical-family labels remain source labels. All measured
            # geometry, including its conservative envelope, is refreshed.
            for k in ('address','bytes_per_lane','lanes','alignment','bank_bytes','bank_count','layout','padding','envelope'):
                rebound['allocations'][bid]['native'][k]=deepcopy(native[k])
        out['candidate_rebinding']={'source_plan_digest':digest(q),'actual_native_by_binding':binding_native,
            'plan':rebound,'validation':verify_plan(p,rebound,c,ctx).as_dict(),
            'applied':False,'domain':ctx['domain'],'source_candidate_retained':True,
            'shadow_IR_digest':allocated_facts['IR_digest'],'shadow_C_digest':scope['code_id']}
        if digest([tvm.ir.save_json(before),p,q,c,ctx,index,request])!=source_digest:
            raise ValueError('shadow diagnostic mutated input')
        out['status']='SHADOW_STORAGE_OBSERVED'
        out['real_semantic_admission']='UNKNOWN'
        out['storage_scope']='lexical and finite Copy/Add routing only; async releases unproved'
        out['shadow_allocation_use_index']=allocation_use_index(shadow,shadow,assigned,observed['lifecycle'])
        # Preserve the checked live node for the internal Copy consumer. No
        # compiler object is exposed in the serialized storage observation.
        if _unaddressed is not None:
            _unaddressed.append(shadow)
        return deepcopy(out)
    except Exception as exc:
        out['diagnostics'].append(type(exc).__name__+': '+str(exc))
        return deepcopy(out)
