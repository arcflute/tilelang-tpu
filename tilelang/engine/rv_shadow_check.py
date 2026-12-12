# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent, bounded storage/Copy checks for an offline shadow module.

The IR reader is lazy (TVM only when called). Value propagation and reservation
checks are stdlib-only and replayable. No transformer or routing helper is used.
"""
from itertools import product
from math import prod
from .rv_contracts import digest
from .rv_mapping_types import wire_equal

GUARD = '#error "TileLang shadow storage observation is not executable"\n'


def check_entry(module):
    """Bind the supported single CPU kernel frame, not a caller's core flag."""
    from tvm import tir, ir
    found = []
    def visit(node, loops):
        if isinstance(node, tir.For):
            visit(node.body, loops + [node])
        elif isinstance(node, tir.BlockRealize):
            visit(node.block, loops)
        elif isinstance(node, tir.Block):
            if 'tilelang.is_cpu_kernel_frame' in node.annotations:
                found.append(bool(node.annotations['tilelang.is_cpu_kernel_frame']) and len(loops) == 1 and
                             isinstance(loops[0].min, tir.IntImm) and int(loops[0].min) == 0 and
                             isinstance(loops[0].extent, tir.IntImm) and int(loops[0].extent) == 1 and
                             loops[0].kind == tir.ForKind.SERIAL)
            if node.init is not None:
                visit(node.init, loops)
            visit(node.body, loops)
        elif isinstance(node, tir.SeqStmt):
            for child in node.seq:
                visit(child, loops)
        elif hasattr(node, 'body'):
            visit(node.body, loops)
    for func in module.functions.values():
        visit(func.body, [])
    valid = len(module.functions) == 1 and found == [True]
    return {'status': 'VALID_UNDER_CONTRACT' if valid else 'INVALID',
            'violations': [] if valid else ['single_CPU_kernel_frame_not_bound'],
            'input_IR': digest(ir.save_json(module)), 'execution_allowed': False}


def read_ir(module):
    """Read actual nodes, lexical ownership and finite dynamic Copy/Add instances."""
    from tvm import tir, ir, arith
    if len(module.functions) != 1:
        raise ValueError('shadow requires one PrimFunc')
    gv, f = next(iter(module.functions.items()))
    if not bool(f.attrs.get('tir.noalias', False)):
        raise ValueError('explicit noalias required')
    analyzer = arith.Analyzer()
    allocations, ops, owned, declared = [], [], {}, {}
    parameters = []
    global_vars = {}
    for i, param in enumerate(f.params):
        b = f.buffer_map.get(param)
        if b is None:
            raise ValueError('only buffer parameters supported')
        if b.data in global_vars: raise ValueError('ambiguous parameter Var')
        global_vars[b.data] = i
        parameters.append({'index': i, 'shape': [int(x) for x in b.shape],
                           'dtype': str(b.dtype), 'scope': b.scope()})

    def constant(expr, env):
        allowed = (tir.IntImm, tir.Var, tir.Add, tir.Sub, tir.Mul)
        nodes = []
        tir.stmt_functor.post_order_visit(expr, nodes.append)
        if any(not isinstance(n, allowed) for n in nodes):
            raise ValueError('non-pure/static shape or address arithmetic')
        value = analyzer.simplify(tir.stmt_functor.substitute(expr, env))
        if not isinstance(value, tir.IntImm):
            raise ValueError('dynamic expression')
        return int(value)

    def canonical(b):
        shape = [constant(x, {}) for x in b.shape]
        if (len(shape) != 2 or min(shape) <= 0 or str(b.dtype) != 'float16' or
                b.strides or int(b.elem_offset) != 0 or b.axis_separators or
                b.buffer_type != 1 or b.data_alignment != 64 or b.offset_factor != 1):
            raise ValueError('only canonical full rank2 FP16 buffers')
        return shape

    def walk(node, path, env, iterations, active, views):
        if isinstance(node, tir.SeqStmt):
            for i, stmt in enumerate(node.seq):
                walk(stmt, path+['seq', i], env, iterations, active, views)
        elif isinstance(node, tir.For):
            lo, extent = constant(node.min, env), constant(node.extent, env)
            if int(node.kind) != 0 or lo != 0 or not 1 <= extent <= 8 or iterations:
                raise ValueError('one bounded serial loop with extent 1..8 required')
            for ordinal in range(extent):
                walk(node.body, path+['body'], {**env, node.loop_var: tir.IntImm(node.loop_var.dtype, lo+ordinal)},
                     [{'path': path, 'ordinal': ordinal, 'minimum': lo, 'extent': extent}], active, views)
        elif isinstance(node, tir.Allocate):
            if node.annotations:
                raise ValueError('unrecognized allocation annotations')
            if constant(node.condition, {}) != 1:
                raise ValueError('conditional allocation')
            shape = [constant(x, {}) for x in node.extents]
            var = node.buffer_var
            if var in active:
                raise ValueError('nested duplicate allocation Var')
            if var not in owned:
                aid = len(allocations)
                owned[var] = aid
                allocations.append({'id': aid, 'path': path, 'shape': shape, 'dtype': str(node.dtype),
                                    'scope': str(var.type_annotation.storage_scope), 'name': var.name,
                                    'decl_path': None})
            elif allocations[owned[var]]['path'] != path:
                raise ValueError('one Var owned by multiple Allocate nodes')
            aid = owned[var]
            instance = str(aid)+':'+','.join(str(x['ordinal']) for x in iterations)
            walk(node.body, path+['body'], env, iterations, {**active, var: (aid, instance)}, views)
        elif isinstance(node, tir.DeclBuffer):
            b = node.buffer
            shape = canonical(b)
            if b.data not in active:
                raise ValueError('DeclBuffer without live Allocate owner')
            aid, _ = active[b.data]
            a = allocations[aid]
            if (shape != a['shape'] or str(b.dtype) != a['dtype'] or b.scope() != a['scope'] or
                    (b.data in declared and not declared[b.data].same_as(b))):
                raise ValueError('noncanonical or duplicate DeclBuffer ownership')
            declared[b.data] = b
            a['decl_path'] = path
            walk(node.body, path+['body'], env, iterations, active, {**views, b.data: b})
        elif isinstance(node, tir.Evaluate):
            call = node.value
            if (not isinstance(call, tir.Call) or getattr(call.op, 'name', '') != 'tir.call_extern'
                    or not len(call.args)):
                raise ValueError('unsupported evaluation')
            kind = getattr(call.args[0], 'value', None)
            modes = {'tl.tpu.copy': (1, 2), 'tl.tpu.add': (2, 1, 1)}.get(kind)
            if not modes or len(call.args) != len(modes) + 1:
                raise ValueError('unsupported operation or operand count')
            accesses = []
            for i, region in enumerate(call.args[1:]):
                if (not isinstance(region, tir.Call) or getattr(region.op, 'name', '') != 'tl.region' or
                        len(region.args) != 4 or not isinstance(region.args[0], tir.BufferLoad)):
                    raise ValueError('unsupported region operand')
                load = region.args[0]; b = load.buffer
                shape = canonical(b)
                mode = constant(region.args[1], {})
                if mode != modes[i]:
                    raise ValueError('Copy direction changed')
                begin = [constant(x, env) for x in load.indices]
                extent = [constant(x, env) for x in region.args[2:]]
                if len(begin) != 2 or any(n <= 0 or l < 0 or l+n > s for l,n,s in zip(begin,extent,shape)):
                    raise ValueError('out of bounds or empty region')
                if b.scope() == 'global':
                    if b.data not in global_vars:
                        raise ValueError('unknown global data Var')
                    space, owner, instance = 'GMEM', global_vars[b.data], 'g'+str(global_vars[b.data])
                else:
                    if b.data not in active or b.data not in views or not views[b.data].same_as(b):
                        raise ValueError('dangling/noncanonical local Buffer use')
                    owner, instance = active[b.data]
                    if begin != [0,0] or extent != shape:
                        raise ValueError('partial local region unsupported')
                    space = 'LMEM'
                accesses.append({'operand': i, 'mode': mode, 'space': space, 'owner': owner, 'instance': instance,
                                 'shape': shape, 'dtype': str(b.dtype), 'scope': b.scope(),
                                 'region': [[x,x+n] for x,n in zip(begin,extent)],
                                 'path': path+['value','args',i+1,'args',0]})
            spaces = [a['space'] for a in accesses]
            if kind == 'tl.tpu.add':
                if spaces != ['LMEM'] * 3:
                    raise ValueError('Add requires local operands')
            elif spaces not in (['GMEM','LMEM'], ['LMEM','GMEM']):
                raise ValueError('only load/store Copy subset')
            if any([hi-lo for lo,hi in a['region']] != extent for a in accesses):
                raise ValueError('unequal tile shapes')
            ops.append({'ordinal': len(ops), 'path': path+['value'], 'iterations': iterations,
                        'operation': str(kind), 'accesses': accesses})
            if len(ops) > 32:
                raise ValueError('Copy instance budget')
        else:
            raise ValueError('unsupported shadow syntax: '+type(node).__name__)

    walk(f.body, ['body'], {}, [], {}, {})
    used = {a['owner'] for op in ops for a in op['accesses'] if a['space']=='LMEM'}
    if used != set(range(len(allocations))) or any(a['decl_path'] is None for a in allocations):
        raise ValueError('unused allocation or missing DeclBuffer')
    if len(allocations) > 16 or not ops:
        raise ValueError('allocation/operation budget')
    return {'schema': 1, 'IR_digest': digest(ir.save_json(module)), 'function': gv.name_hint,
            'attributes': {str(k):str(v) for k,v in f.attrs.items() if not str(k).startswith('tilelang.tpu.lmem.')},
            'parameters': parameters, 'allocations': allocations, 'operations': ops}


def symbolic_flow(facts, names):
    """Read all inputs before each write. Keep ordered, per-operation FP16 boundaries.

    Intern expression trees by digest to bound fan-out. A value carries its
    defining source task as well as its expression, even for identical loads.
    """
    memory, trace, writes = {}, {}, []
    if len(names) != len(facts['operations']) or len(names) > 32:
        raise ValueError('value-flow operation count')
    for n, op in zip(names, facts['operations']):
        kind = op.get('operation', 'tl.tpu.copy')
        args = op['accesses']
        modes = {'tl.tpu.copy': [1, 2], 'tl.tpu.add': [2, 1, 1]}.get(kind)
        if not modes or not wire_equal([a['mode'] for a in args], modes) or n in trace:
            raise ValueError('operation, arity, modes or task identity')
        shape = [hi-lo for lo, hi in args[0]['region']]
        if len(shape) != 2 or min(shape) < 1 or prod(shape) > 4096:
            raise ValueError('routing cell budget')
        cells, reads = [], []
        for a in args:
            if ([hi-lo for lo,hi in a['region']] != shape or a['dtype'] != 'float16'
                    or any(lo < 0 for lo,hi in a['region'])):
                raise ValueError('routing geometry')
            coords = list(product(*(range(lo,hi) for lo,hi in a['region'])))
            cells.append(coords)
            if a['mode'] == 1:
                values = []
                for cell in coords:
                    key = (a['space'], a['instance'], cell)
                    if key in memory:
                        values.append(memory[key])
                    elif a['space'] == 'GMEM':
                        values.append(('input', a['owner'], cell))
                    else:
                        raise ValueError('undefined local read')
                reads.append(values)
        dst = modes.index(2)
        target = args[dst]
        if kind == 'tl.tpu.add':
            if any(a['space'] != 'LMEM' for a in args):
                raise ValueError('nonlocal arithmetic')
            values = [digest(['FP16Add', l, r, 'round=0', 'sat=0,false'])
                      for l,r in zip(*reads)]
        else:
            values = reads[0]
        trace[n] = digest([kind, reads, values])
        for cell, value in zip(cells[dst], values):
            memory[target['space'],target['instance'],cell] = (n, value)
            if target['space'] == 'GMEM':
                writes.append([n,target['owner'],list(cell),value])
    return {'tasks':trace, 'global_writes':writes}


def value_trace(facts):
    return symbolic_flow(facts, [op['ordinal'] for op in facts['operations']])['global_writes']


def check_facts(original, shadow, program, index, request, provenance):
    """Check actual-IR observations. The producer is deliberately not imported."""
    bad = []
    def need(ok, rule):
        if not ok: bad.append(rule)
    try:
        need(set(provenance)=={'inputs','allocations','operations'}, 'unknown_provenance_field')
        need(provenance['inputs']==[original['IR_digest'],digest(program),digest(index),digest(request)], 'stale_provenance')
        need(original['parameters']==shadow['parameters'] and original['attributes']==shadow['attributes'], 'ABI_or_attributes_changed')
        old, new = original['operations'],shadow['operations']
        need(len(old)==len(new)==len(program['tasks'])==len(provenance['operations']), 'Copy_count_changed')
        need(not any(o['iterations'] for o in new), 'shadow_not_finitely_instantiated')
        uses = {(u['task'],u['operand']):u for u in request['uses']}
        slots = {s['id']:s for s in request['slots']}
        slot_to_owner = {}
        for ordinal,(a,b,t,link) in enumerate(zip(old,new,program['tasks'],provenance['operations'])):
            need(link['source_task']==t['name'] and link['source_origin']==t['origin'] and
                 wire_equal(link['source_iteration'],t['iteration']) and link['shadow_ordinal']==ordinal, 'task_order_or_provenance')
            if (a.get('operation','tl.tpu.copy') != t['operation'] or b.get('operation','tl.tpu.copy') != t['operation']
                    or not len(a['accesses']) == len(b['accesses']) == len(t['accesses'])):
                raise ValueError('operation_or_arity_changed')
            expected_links=[]
            for i,(x,y) in enumerate(zip(a['accesses'],b['accesses'])):
                loc=index['task_uses'][t['name']][i]['sites']['before_address']
                need(x['path']==loc['load_path'], 'original_use_selector')
                need(wire_equal([[z['path'],z['ordinal']] for z in a['iterations']],
                                [[z['loop_path'],z['ordinal']] for z in loc['iteration_bindings']]), 'original_iteration_selector')
                need(all(x[k]==y[k] for k in ('mode','space','shape','dtype','scope','region')), 'operand_geometry_or_direction')
                if x['space']=='GMEM':
                    need(x['owner']==y['owner'], 'GMEM_parameter_changed')
                    continue
                u=uses[t['name'],i];sid=u['slot'];s=slots[sid]
                need(original['allocations'][x['owner']]['path']==s['allocation_templates']['before_address']['path'], 'wrong_source_allocation_family')
                if sid in slot_to_owner: need(slot_to_owner[sid]==y['owner'], 'one_slot_multiple_buffers')
                slot_to_owner[sid]=y['owner']
                expected_links.append({'operand':i,'slot':sid})
            need(link['bindings']==expected_links, 'missing_or_wrong_use_link')
        need(set(slot_to_owner)==set(slots), 'missing_slot')
        need(len(set(slot_to_owner.values()))==len(slots)==len(shadow['allocations']), 'merged_or_extra_allocations')
        need(provenance['allocations']==[{'slot':s['id'],'shadow_owner':slot_to_owner.get(s['id'])} for s in request['slots']], 'allocation_provenance')
        for sid,owner in slot_to_owner.items():
            s=slots[sid];a=shadow['allocations'][owner];template=s['allocation_templates']['before_address']
            need(a['shape']==[int(x) for x in template['shape']] and a['dtype']==template['dtype'] and a['scope']==template['scope'], 'slot_template_changed')
        names = [t['name'] for t in program['tasks']]
        need(symbolic_flow(original,names)==symbolic_flow(shadow,names), 'symbolic_value_flow_changed')
    except (KeyError,ValueError,TypeError,IndexError) as exc:
        bad.append('unsupported_or_malformed_shadow:'+str(exc))
        slot_to_owner={}
    return {'status':'INVALID' if bad else 'VALID_UNDER_CONTRACT', 'violations':sorted(set(bad)),
            'slot_to_owner':slot_to_owner,'original_IR':original['IR_digest'],'shadow_IR':shadow['IR_digest'],
            'symbolic_domain':'finite synchronous FP16 Copy/Add routing; no asynchronous or hardware proof',
            'production_applied':False,'async_schedule_applied':False,'execution_allowed':False}


def check_ir(original, shadow, program, index, request, provenance):
    try:
        a,b=read_ir(original),read_ir(shadow)
        return check_facts(a,b,program,index,request,provenance),a,b
    except (ValueError,TypeError) as exc:
        return {'status':'INVALID','violations':[str(exc)],'execution_allowed':False},None,None


def check_addresses(problem, addresses, facts, slot_to_owner, limits):
    """All used slots independently reserved; native serial liveness is weaker."""
    bad=[]
    def need(ok,rule):
        if not ok:bad.append(rule)
    try:
        need(problem['buffer_count']==len(problem['buffers'])==len(facts['allocations'])==len(addresses),
             'native_buffer_count')
        cap=problem['capacity'];align=problem['alignment'];banks=problem['bank_count'];bank_size=problem['bank_size']
        need(cap>0 and align>0 and banks*bank_size==cap,'native_capacity_geometry')
        need(0<limits['budget']<=cap,'reservation_budget')
        intervals=[]
        for i,(b,address,a) in enumerate(zip(problem['buffers'],addresses,facts['allocations'])):
            need(type(address) is int and address>=0 and address%align==0,'native_alignment')
            need(b['name']==a['name'] and b['size']>0,'native_problem_owner')
            # Rank2 FP16 geometry from the existing shared native layout:
            # {n=1,c=rows,h=1,w=cols}, 64 lanes and 64-byte EU alignment.
            need(align==64 and b['size']==((a['shape'][0]+63)//64)*((a['shape'][1]*2+63)//64)*64,
                 'native_size_or_padding')
            end=address+b['size'];intervals.append((address,end))
            need(end<=cap,'native_capacity')
            for lo,hi in limits['reserved']:
                need(0<=lo<hi<=cap,'reserved_interval')
                need(end<=lo or hi<=address,'reserved_overlap')
        need(sum(b['size'] for b in problem['buffers'])<=limits['budget'],'reservation_budget_exceeded')
        for i,(lo,hi) in enumerate(intervals):
            for other,end in intervals[i+1:]:need(hi<=other or end<=lo,'distinct_slots_overlap')
        need(set(slot_to_owner.values())==set(range(len(intervals))), 'slot_native_coverage')
    except (KeyError,ValueError,TypeError,IndexError,ZeroDivisionError) as exc:
        bad.append('invalid_native_problem:'+str(exc))
    return {'status':'INVALID' if bad else 'VALID_UNDER_CONTRACT','violations':sorted(set(bad)),
            'domain':'native compiler geometry + explicit offline reservation; real reserved/credit rights remain separate',
            'inputs':digest([problem,addresses,facts,slot_to_owner,limits]),'execution_allowed':False}


def check_native(module, slot_to_owner, limits):
    """Read the actual native pass result, not the producer's address report."""
    try:
        facts = read_ir(module)
        attrs = next(iter(module.functions.values())).attrs
        prefix = 'tilelang.tpu.lmem.problem.'
        problem = {k: int(attrs[prefix+k]) for k in
                   ('capacity', 'alignment', 'bank_count', 'bank_size', 'buffer_count')}
        problem['buffers'] = []
        addresses = []
        for i in range(problem['buffer_count']):
            key = prefix+'buffer.'+str(i)+'.'
            name = str(attrs[key+'name'])
            problem['buffers'].append({'name': name, **{k: int(attrs[key+k]) for k in ('size', 'start', 'end')}})
            addresses.append(int(attrs['tilelang.tpu.lmem.address.'+name]))
        result = check_addresses(problem, addresses, facts, slot_to_owner, limits)
        result.update(actual_IR=facts['IR_digest'], actual_addresses=addresses, actual_problem=problem)
        return result
    except (KeyError, ValueError, TypeError) as exc:
        return {'status': 'INVALID', 'violations': ['native_IR_unreadable:'+str(exc)], 'execution_allowed': False}


def check_c(original_program, original_code, shadow_program, shadow_code):
    """Actual C observations in both modules, with no emitter/proposer call."""
    import re
    from .rv_c_observation import inspect_c, closing, UnsupportedC
    old, new = inspect_c(original_program, original_code), inspect_c(shadow_program, shadow_code)
    bad = []
    if not shadow_code['source'].startswith(GUARD):
        bad.append('shadow_compile_guard_missing')
    for label, observed in (('original', old), ('shadow', new)):
        if observed['structure'] != 'MATCHED_SUPPORTED_C_STRUCTURE':
            bad.append(label+'_C_not_matched')
    # The supported native emitter changes the kernel body only. Keep helpers,
    # ABI wrapper, entry/exit and all file-scope declarations byte-identical.
    # This supplements (not replaces) the statement/operand parser above.
    try:
        def outside_body(program, source):
            fname = program['tasks'][0]['origin'].split('/')[0]
            start = re.search(r'\bvoid\s+'+re.escape(fname)+r'\([^)]*\)\s*\{', source)
            if start is None:
                raise UnsupportedC('function missing')
            opening = start.end()-1
            end = closing(source, opening, '{', '}')
            return source[:opening+1], source[end:]
        if outside_body(original_program, original_code['source']) != outside_body(
                shadow_program, shadow_code['source'].removeprefix(GUARD)):
            bad.append('outside_kernel_body_changed')
    except (UnsupportedC, KeyError, IndexError):
        bad.append('unrecognized_file_structure')
    if not bad:
        def sequence(observed, program):
            return [(observed['instances'][t['name']]['call']['name'],
                     observed['instances'][t['name']]['call']['args'],
                     [(x['name'], x['args'][0], x['args'][1:3], x['args'][4])
                      if x['name'] in ('rvt_tr', 'rvt_gr') else (x['name'], x['args'])
                      for x in observed['instances'][t['name']]['configurations']]) for t in program['tasks']]
        if sequence(old, original_program) != sequence(new, shadow_program):
            bad.append('issue_or_configuration_order_changed')
        if old['body_waits'] or new['body_waits'] or old['wrapper_wait']['args'] != new['wrapper_wait']['args']:
            bad.append('ordinary_R_waits_changed')
    return {'status': 'INVALID' if bad else 'VALID_UNDER_CONTRACT', 'violations': bad,
            'original': old, 'shadow': new, 'execution_allowed': False}
