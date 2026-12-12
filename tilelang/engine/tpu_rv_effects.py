# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Explain the actual RV lowering; does not transform IR or emit instructions."""
import re
from collections import Counter
from tvm import tir, arith, ir
from .taskgraph import Access, Task, diagnose, verify_graph
from .rv_contracts import digest, fact, unknown_contract
from .rv_lifecycle import program_from_tasks, original_plan
from .rv_plan_verify import verify_plan
from .rv_resources import resource_context


def _name(call):
    if isinstance(call, tir.Call) and getattr(call.op, "name", None) == "tir.call_extern":
        return str(call.args[0].value)
    return None


def _calls(func):
    result = []
    tir.stmt_functor.post_order_visit(func.body, lambda n: result.append(n) if _name(n) else None)
    return result


def _allocation_scopes(module, stage):
    """Record lexical allocation scopes at a named IR stage, without flattening
    them into asynchronous lifetimes. Keep Vars privately for identity joins.
    """
    result, variables = [], []
    if module is None:
        return result, variables
    for _, func in module.functions.items():
        fname = str(func.attrs.get("global_symbol", "anonymous"))
        def add(var, dtype, shape, node, loops, path, body_path):
            key = f"{fname}/{stage}/allocation{len(result)}"
            result.append({"id": key, "buffer": var.name, "dtype": str(dtype),
                           "shape": [str(x) for x in shape], "enclosing_loops": list(loops),
                           "stage": stage, "scope_kind": type(node).__name__,
                           "function": fname, "path": list(path), "body_path": list(body_path),
                           "scope": str(getattr(var.type_annotation, 'storage_scope', 'UNKNOWN')),
                           "unconditional": not isinstance(node, tir.Allocate) or
                               (isinstance(node.condition, tir.IntImm) and bool(node.condition.value)),
                           "release_semantics": "lexical scope only; no asynchronous completion claim"})
            variables.append((var, key))
        def visit(node, loops, path):
            if isinstance(node, tir.For):
                visit(node.body, loops + ({"var": node.loop_var.name, "min": str(node.min),
                      "extent": str(node.extent), "kind": str(node.kind), "path": list(path)},), path + ('body',))
            elif isinstance(node, tir.Allocate):
                add(node.buffer_var, node.dtype, node.extents, node, loops, path, path + ('body',))
                visit(node.body, loops, path + ('body',))
            elif isinstance(node, tir.BlockRealize):
                visit(node.block, loops, path + ('block',))
            elif isinstance(node, tir.Block):
                for i,b in enumerate(node.alloc_buffers):
                    add(b.data, b.dtype, b.shape, node, loops, path + ('alloc_buffers',i), path + ('body',))
                if node.init is not None:
                    visit(node.init, loops, path + ('init',))
                visit(node.body, loops, path + ('body',))
            elif isinstance(node, tir.SeqStmt):
                for i,child in enumerate(node.seq):
                    visit(child, loops, path + ('seq',i))
            elif isinstance(node, tir.IfThenElse):
                visit(node.then_case, loops, path + ('then_case',))
                if node.else_case is not None:
                    visit(node.else_case, loops, path + ('else_case',))
            elif hasattr(node, "body"):
                # Enumeration only. The semantic walker separately rejects
                # unknown wrappers rather than inferring their execution.
                visit(node.body, loops, path + ('body',))
        visit(func.body, (), ('body',))
    return result, variables


def _storage_stage(module, stage):
    """Read actual nodes/Var identity. Printed names are labels, never joins."""
    if len(module.functions) != 1:
        raise ValueError('finite allocation/use indexing requires one PrimFunc')
    allocations, variables = _allocation_scopes(module, stage)
    out = {'ir_digest': digest(ir.save_json(module)), 'allocations': allocations, 'uses': [], 'buffers': []}
    private = []
    for gv, func in module.functions.items():
        fname = str(func.attrs.get('global_symbol', gv.name_hint))
        calls = _calls(func); data_vars = []; buffers = []; loop_keys = {}
        def register_loop(node):
            if isinstance(node,tir.For): loop_keys[node.loop_var]=f'loop{len(loop_keys)}:{node.loop_var.name}'
        tir.stmt_functor.post_order_visit(func.body,register_loop)
        def identity(obj, objects, prefix):
            matches = [i for i,x in enumerate(objects) if x.same_as(obj)]
            if not matches: objects.append(obj);matches=[len(objects)-1]
            return f'{fname}/{stage}/{prefix}{matches[0]}'
        def use(call, path, loops):
            if _name(call) not in ('tl.tpu.copy','tl.tpu.add'): return
            origin = f'{fname}/t{calls.index(call)}'
            for i,expr in enumerate(call.args[1:]):
                if not isinstance(expr,tir.Call) or getattr(expr.op,'name',None)!='tl.region' or not isinstance(expr.args[0],tir.BufferLoad):
                    continue
                b=expr.args[0].buffer
                bid=identity(b,buffers,'buffer');vid=identity(b.data,data_vars,'data')
                if not any(x['id']==bid for x in out['buffers']):
                    out['buffers'].append({'id':bid,'data_var':vid,'label':b.name,'scope':b.scope(),'dtype':str(b.dtype),
                        'shape':[int(x) if isinstance(x,tir.IntImm) else str(x) for x in b.shape],
                        'strides':[str(x) for x in b.strides],'elem_offset':str(b.elem_offset)})
                candidates=[key for var,key in variables if var.same_as(b.data) and
                    any(a['id']==key and list(path)[:len(a['body_path'])]==a['body_path'] for a in allocations)]
                uid=f'{origin}/{stage}/operand{i}'
                row={'id':uid,'function':fname,'global_var':gv.name_hint,'origin':origin,'operand':i,
                     'call_path':list(path),'region_path':list(path)+['args',i+1],
                     'load_path':list(path)+['args',i+1,'args',0],
                     'buffer':bid,'data_var':vid,'allocation':candidates[0] if len(candidates)==1 else None,
                     'allocation_status':'UNIQUE_VAR_AND_LEXICAL_SCOPE' if len(candidates)==1 else
                        'EXTERNAL' if b.scope()=='global' else 'AMBIGUOUS_OR_MISSING',
                     'enclosing_loops':[{'path':list(lp),'min':str(loop.min),'extent':str(loop.extent),
                                         'var_label':loop.loop_var.name, 'semantic_id':loop_keys[loop.loop_var]} for loop,lp in loops]}
                out['uses'].append(row);private.append((call,i,b,row,loops))
        def visit(node,path,loops):
            if isinstance(node,tir.For):visit(node.body,path+('body',),loops+((node,path),))
            elif isinstance(node,tir.SeqStmt):
                for i,x in enumerate(node.seq):visit(x,path+('seq',i),loops)
            elif isinstance(node,tir.BlockRealize):visit(node.block,path+('block',),loops)
            elif isinstance(node,tir.Block):
                if node.init is not None:visit(node.init,path+('init',),loops)
                visit(node.body,path+('body',),loops)
            elif isinstance(node,tir.IfThenElse):
                visit(node.then_case,path+('then_case',),loops)
                if node.else_case is not None:visit(node.else_case,path+('else_case',),loops)
            elif isinstance(node,tir.Evaluate) and _name(node.value):use(node.value,path+('value',),loops)
            elif hasattr(node,'body'):visit(node.body,path+('body',),loops)
        visit(func.body,('body',),())
        for a in allocations:
            if a['function']==fname:
                var=next(v for v,k in variables if k==a['id'])
                a['data_var']=identity(var,data_vars,'data');a['global_var']=gv.name_hint
    return out,private


def allocation_use_index(original, before, after, program):
    """Finite, read-only TIR sites for a later transformation to resolve.

    A cross-pass link requires unique structural call equality AND the same
    data Var object. Constant singleton loops may be substituted at their
    unique iteration (the normal pipeline removes these loops). Ambiguity is
    retained; no displayed-name fallback.
    """
    from copy import deepcopy
    stages={};priv={}
    for stage,module in (('input',original),('before_address',before),('after_address',after)):
        if module is None: raise ValueError('input IR required for allocation/use indexing')
        stages[stage],priv[stage]=_storage_stage(module,stage)
    uses={};gaps=[]
    for t in program['tasks']:
        uses[t['name']]=[]
        for i,a in enumerate(t['accesses']):
            anchor=[x for x in priv['after_address'] if x[3]['origin']==t['origin'] and x[1]==i]
            row={'task':t['name'],'origin':t['origin'],'iteration':deepcopy(t['iteration']), 'operand':i,
                 'storage':a['storage'],'mode':a['mode'],'space':a['space'],'region':deepcopy(a['region']),
                 'observed_native':deepcopy(a['native']),'sites':{},'input_family':None}
            if len(anchor)==1:
                call,_,buffer,_,after_loops=anchor[0]
                ordinal_by_var={}
                # Loop labels are the existing semantic expansion's identities;
                # actual Var identity links them to the other stages below.
                for (loop,_),info in zip(after_loops,anchor[0][3]['enclosing_loops']):
                    key=info['semantic_id']
                    if key in dict(t['iteration']): ordinal_by_var[loop.loop_var]=dict(t['iteration'])[key]
                def singleton_call(value, loops):
                    substitutions = {loop.loop_var: loop.min for loop, _ in loops
                        if isinstance(loop.min, tir.IntImm) and
                        isinstance(loop.extent, tir.IntImm) and int(loop.extent) == 1 and
                        loop.kind == tir.ForKind.SERIAL}
                    return arith.Analyzer().simplify(tir.stmt_functor.substitute(value, substitutions))
                for stage in stages:
                    # A common RHS can occur at the same operand index in
                    # structurally identical Adds. TIR may alpha-rename their
                    # other buffers. Require the whole ordered data-Var tuple.
                    links=[x for x in priv[stage] if x[1]==i and x[2].data.same_as(buffer.data)
                           and len(x[0].args) == len(call.args)
                           and all(lhs.args[0].buffer.data.same_as(rhs.args[0].buffer.data)
                                   for lhs, rhs in zip(x[0].args[1:], call.args[1:]))
                           and (ir.structural_equal(x[0],call) or
                                ir.structural_equal(singleton_call(x[0], x[4]),
                                                    singleton_call(call, after_loops)))] if stage!='after_address' else anchor
                    if len(links)!=1:
                        gaps.append({'task':t['name'],'operand':i,'stage':stage,'reason':'non_unique_call_and_Var_identity'});continue
                    _,_,_,site,loops=links[0];site=deepcopy(site);bindings=[]
                    for loop,lp in loops:
                        matches=[v for var,v in ordinal_by_var.items() if var.same_as(loop.loop_var)]
                        ordinal=matches[0] if len(matches)==1 else 0 if isinstance(loop.extent,tir.IntImm) and int(loop.extent)==1 else None
                        bindings.append({'loop_path':list(lp),'ordinal':ordinal,'minimum':str(loop.min),'extent':str(loop.extent)})
                    site['iteration_bindings']=bindings
                    if any(x['ordinal'] is None for x in bindings): gaps.append({'task':t['name'],'stage':stage,'reason':'loop_instance_link_unknown'})
                    row['sites'][stage]=site
                row['input_family']=row['sites'].get('input',{}).get('allocation')
            else:gaps.append({'task':t['name'],'operand':i,'reason':'after_address_use_missing_or_ambiguous'})
            uses[t['name']].append(row)
    return {'schema':1,'kind':'RV_TIR_ALLOCATION_USE_INDEX','program_digest':digest(program),
            'stages':stages,'task_uses':uses,'diagnostics':gaps,
            'identity_basis':'actual TIR Buffer/data Var identity and version-bound structural paths; no name joins',
            'applied_to_IR':False}


def resolve_storage_site(module, index, stage, site, field='load_path'):
    """Read-only consumer primitive: resolve a locator only in its bound IR."""
    if digest(ir.save_json(module))!=index['stages'][stage]['ir_digest']:
        raise ValueError('IR identity changed; storage locator expired')
    from .rv_mapping_types import wire_equal
    rows=[x for x in index['stages'][stage]['uses'] if x['id']==site.get('id')]
    if (len(rows)!=1 or field not in ('load_path','region_path','call_path') or
            any(not wire_equal(site.get(k),v) for k,v in rows[0].items())):
        raise ValueError('site is not a registered selector in this IR index')
    allowed={'body','block','seq','then_case','else_case','alloc_buffers','init','value','args'}
    def resolve(path):
        node=module[site['global_var']]
        for part in path:
            if type(part) is int:node=node[part]
            elif part in allowed:node=getattr(node,part)
            else:raise ValueError('unsupported structural selector')
        return node
    use=resolve(site['load_path'])
    if not isinstance(use,tir.BufferLoad):raise ValueError('operand is not a BufferLoad')
    if site.get('allocation') is not None:
        allocations=[a for a in index['stages'][stage]['allocations'] if a['id']==site['allocation']]
        if len(allocations)!=1:raise ValueError('allocation selector is ambiguous')
        allocation=resolve(allocations[0]['path'])
        var=allocation.buffer_var if isinstance(allocation,tir.Allocate) else allocation.data if isinstance(allocation,tir.Buffer) else None
        if var is None or not var.same_as(use.buffer.data):
            raise ValueError('actual allocation and operand data Vars differ')
    return resolve(site[field])



def explain(before, after, events, original=None, context=None):
    """Join semantic calls, native allocation and observed C++ emission once.

    Static loops are expanded only within a small analysis budget. Unknown
    control flow is explicitly conservative. IDs identify both the static IR
    origin and the finite iteration instance; no dependence distance is shifted.
    """
    records = [{str(k): str(v) for k, v in e.items()} for e in events]
    emitted = {e["task_id"]: e for e in records if e["kind"] == "operation"}
    allocs = {e["buffer"]: e for e in records if e["kind"] == "allocation"}
    allocation_counts = Counter(e["buffer"] for e in records if e["kind"] == "allocation")
    tasks, notes = [], []
    input_scopes, input_variables = _allocation_scopes(original, "input")
    before_scopes, _ = _allocation_scopes(before, "before_address")
    after_scopes, _ = _allocation_scopes(after, "after_address")
    for gv, func in after.functions.items():
        fname = str(func.attrs["global_symbol"])
        old = before[gv]
        calls, old_calls = _calls(func), _calls(old)
        if len(calls) != len(old_calls) or any(not ir.structural_equal(a, b) for a, b in zip(calls, old_calls)):
            raise ValueError("semantic call identity changed across address assignment")
        call_ids = {c: f"{fname}/t{i}" for i, c in enumerate(calls)}
        if set(call_ids.values()) != {k for k in emitted if k.startswith(fname + "/")}:
            raise ValueError("IR/emission identity mismatch; refusing a guessed configuration trace")
        buffers = {}
        for b in func.buffer_map.values():
            buffers[b.data] = f"{fname}/buffer{len(buffers)}:{b.data.name}"
        def register(node):
            if isinstance(node, tir.Allocate) and node.buffer_var not in buffers:
                buffers[node.buffer_var] = f"{fname}/buffer{len(buffers)}:{node.buffer_var.name}"
        tir.stmt_functor.post_order_visit(func.body, register)
        # Views with different shape/stride/offset cannot share rectangular
        # coordinates merely because they share one data Var.
        layouts = {}
        def register_layout(node):
            if isinstance(node, tir.BufferLoad):
                b = node.buffer
                signature = (str(b.dtype), tuple(str(x) for x in b.shape),
                             tuple(str(x) for x in b.strides), str(b.elem_offset))
                layouts.setdefault(b.data, set()).add(signature)
        tir.stmt_functor.post_order_visit(func.body, register_layout)
        active_allocations = {}
        lexical_scopes = {}
        def register_scope(node):
            if isinstance(node, (tir.Allocate, tir.Block)):
                lexical_scopes[node] = f"{fname}/scope{len(lexical_scopes)}"
        tir.stmt_functor.post_order_visit(func.body, register_scope)
        noalias = bool(func.attrs.get("tir.noalias", False))
        analyzer = arith.Analyzer()
        def integer(expr, bindings):
            value = analyzer.simplify(tir.stmt_functor.substitute(expr, bindings))
            return int(value.value) if isinstance(value, tir.IntImm) else None
        def access(expr, bindings):
            if not isinstance(expr, tir.Call) or getattr(expr.op, "name", None) != "tl.region":
                raise ValueError("unsupported semantic tensor operand")
            load = expr.args[0]
            if not isinstance(load, tir.BufferLoad):
                raise ValueError("region does not retain a logical BufferLoad")
            b = load.buffer
            if b.data not in buffers:
                buffers[b.data] = f"{fname}/buffer{len(buffers)}:{b.data.name}"
            local = b.scope() in ("shared", "shared.dyn", "local", "local.fragment")
            bounds = []
            for index, extent in zip(load.indices, expr.args[2:]):
                lo, size = integer(index, bindings), integer(extent, bindings)
                if lo is None or size is None or size <= 0:
                    bounds = None
                    break
                bounds.append((lo, lo + size))
            if (len(load.indices) != len(expr.args) - 2 or b.strides or
                    integer(b.elem_offset, bindings) != 0 or len(layouts.get(b.data, ())) != 1):
                bounds = None
            native = None
            scope_info = active_allocations.get(b.data)
            storage = scope_info["instance"] if scope_info else buffers[b.data]
            key = b.data.name
            if local and key in allocs and allocation_counts[key] == 1:
                a = allocs[key]
                native = {k: int(a[k]) for k in ("address", "bytes_per_lane", "lanes", "alignment", "bank_bytes", "bank_count")}
                native.update(layout=a["layout"], allocation=storage,
                              lexical_scope=scope_info["scope"] if scope_info else "UNKNOWN",
                              allocation_iterations=list(scope_info["iterations"]) if scope_info else [],
                              envelope="all_lanes_conservative", version="original_unversioned",
                              logical_shape=[str(x) for x in b.shape], dtype=str(b.dtype),
                              padding="included_in_native_per_lane_envelope",
                              lifetime="lowered_IR_allocation_scope; no early reuse proof",
                              source="observed native allocator attribute + codegen native size helper")
                candidates = [scope for var, scope in input_variables if var.same_as(b.data)]
                native["input_lexical_scope"] = candidates[0] if len(candidates) == 1 else None
                native["input_scope_link_basis"] = "same_TIR_Var_identity" if len(candidates) == 1 else "UNKNOWN: no unique Var identity across lowering"
                native["banks_touched_per_lane_envelope"] = list(range(native["address"] // native["bank_bytes"],
                    (native["address"] + native["bytes_per_lane"] - 1) // native["bank_bytes"] + 1))
            space = "LMEM" if local else "GMEM" if b.scope() == "global" else "UNKNOWN"
            return Access(storage, int(expr.args[1].value), space,
                          tuple(bounds) if bounds is not None else None, not local and not noalias, native)
        def walk(stmt, bindings, iterations, uncertainty):
            if len(tasks) >= 128:
                raise ValueError("finite analysis budget exceeded")
            if isinstance(stmt, tir.SeqStmt):
                for part in stmt.seq:
                    walk(part, bindings, iterations, uncertainty)
            elif isinstance(stmt, tir.For):
                # Stable loop identity depends on the IR node, not expansion order.
                loop = loop_ids[stmt.loop_var]
                lo, size = integer(stmt.min, bindings), integer(stmt.extent, bindings)
                if stmt.kind not in (tir.ForKind.SERIAL, tir.ForKind.UNROLLED) or stmt.thread_binding is not None or stmt.annotations:
                    notes.append("unsupported loop kind/binding/annotations: " + loop)
                    walk(stmt.body, bindings, iterations, uncertainty + ("unsupported_loop_semantics",))
                elif lo is None or size is None or not 0 <= size <= 8:
                    notes.append("unexpanded loop: " + loop)
                    walk(stmt.body, bindings, iterations, uncertainty + ("unknown_or_large_loop_relation",))
                else:
                    for ordinal in range(size):
                        env = dict(bindings);env[stmt.loop_var] = tir.IntImm(stmt.loop_var.dtype, lo + ordinal)
                        walk(stmt.body, env, iterations + ((loop, ordinal),), uncertainty)
            elif isinstance(stmt, tir.IfThenElse):
                condition = integer(stmt.condition, bindings)
                if condition is not None:
                    branch = stmt.then_case if condition else stmt.else_case
                    if branch is not None:
                        walk(branch, bindings, iterations, uncertainty)
                else:
                    for branch in (stmt.then_case, stmt.else_case):
                        if branch is not None:
                            walk(branch, bindings, iterations, uncertainty + ("conditional_control_unknown",))
            elif isinstance(stmt, tir.Evaluate) and _name(stmt.value):
                call = stmt.value; origin = call_ids[call]; operation = _name(call)
                emission = emitted[origin]; c = emission["emitted_c"]
                if emission["operation"] != operation:
                    raise ValueError("IR/emission operation identity mismatch")
                unknown = list(uncertainty)
                operands, operand_origins, resource = [], [], "unknown"
                if operation in ("tl.tpu.copy", "tl.tpu.add"):
                    for operand in call.args[1:]:
                        operands.append(access(operand, bindings))
                        b = operand.args[0].buffer
                        operand_origins.append({
                            "data_var": b.data.name, "buffer_name": b.name,
                            "dtype": str(b.dtype),
                            "logical_shape": [int(x.value) if isinstance(x, tir.IntImm) else str(x) for x in b.shape],
                            "parameter_index": next((i for i, param in enumerate(func.params)
                                if param in func.buffer_map and func.buffer_map[param].data.same_as(b.data)), None)})
                    if any(str(a.args[0].buffer.dtype) != "float16" for a in call.args[1:]):
                        unknown.append("dtype_outside_M1_FP16_scope")
                    resource = "tensor_dma" if operation.endswith("copy") else "tensor_arithmetic"
                    if any(a.space == "UNKNOWN" for a in operands):
                        unknown.append("unsupported_address_space")
                    if any(a.region is None for a in operands):
                        unknown.append("dynamic_or_unknown_region")
                    if any(a.space == "LMEM" and a.native is None for a in operands):
                        unknown.append("native_allocation_unknown")
                else:
                    unknown.append("unsupported_operation_or_implicit_scratch")
                # These are actual emitted calls captured at codegen, not a
                # high-level opcode -> register-number lookup table.
                regs = set(re.findall(r"\brvt_(tr|gr|cr)\(\s*(\d+)\s*,", c))
                state_names = {kind.upper() + number for kind, number in regs}
                state_names.update("CFG:" + key for key in re.findall(r"\brvt_cfg_([a-zA-Z0-9_]+)\(", c))
                descriptors = [e for e in records if e["kind"] == "descriptor" and e["task_id"] == origin]
                if not {e["register"] for e in descriptors}.issubset(state_names):
                    raise ValueError("descriptor side channel differs from actual emitted fragment")
                states = tuple(Access("state:" + s, 3, "configuration") for s in sorted(state_names))
                if not states and operation in ("tl.tpu.copy", "tl.tpu.add"):
                    unknown.append("missing_late_configuration_evidence")
                completion = None
                if "rvt_sync" in c or operation.startswith("rvt_sync"):
                    completion = {"scope": "UNKNOWN", "proven": False,
                                  "evidence": "emitted sync request; SDK blocking/visibility contract not supplied"}
                instance = origin + ("@" + ",".join(f"{k}={v}" for k, v in iterations) if iterations else "")
                tasks.append(Task(instance, origin, operation, tuple(operands), states,
                                  iterations, tuple(sorted(set(unknown))), completion,
                                  {"before_address_ir": str(old_calls[calls.index(call)]),
                                   "after_address_ir": str(call), "span": str(call.span),
                                   "emitted_c": c, "descriptors": descriptors,
                                   "operand_origins": operand_origins,
                                   "sdk_internal_effects": "UNKNOWN", "configuration_capture": "UNKNOWN",
                                   "execution_condition": "UNKNOWN" if uncertainty else "finite_unconditional",
                                   "implicit_scratch": "none_emitted_for_supported_Copy_Add; SDK internals UNKNOWN"}, resource))
            elif isinstance(stmt, tir.Allocate):
                condition = integer(stmt.condition, bindings)
                if condition == 0:
                    return
                extra = () if condition == 1 else ("allocation_condition_unknown",)
                if stmt.annotations:
                    extra += ("allocation_annotations_unknown",)
                prior = active_allocations.get(stmt.buffer_var)
                base = buffers[stmt.buffer_var]
                scope_id = lexical_scopes[stmt]
                suffix = ",".join(f"{k}={v}" for k, v in iterations)
                active_allocations[stmt.buffer_var] = {
                    "scope": scope_id, "iterations": iterations,
                    "instance": base + "@" + scope_id + ("[" + suffix + "]" if suffix else "")}
                walk(stmt.body, bindings, iterations, uncertainty + extra)
                if prior is None:
                    active_allocations.pop(stmt.buffer_var)
                else:
                    active_allocations[stmt.buffer_var] = prior
            elif isinstance(stmt, tir.DeclBuffer):
                walk(stmt.body, bindings, iterations, uncertainty)
            elif isinstance(stmt, tir.LetStmt):
                env = dict(bindings)
                env[stmt.var] = tir.stmt_functor.substitute(stmt.value, bindings)
                calls_in_value = []
                tir.stmt_functor.post_order_visit(stmt.value, lambda n: calls_in_value.append(n) if isinstance(n, tir.Call) else None)
                extra = ("let_value_effects_unknown",) if calls_in_value else ()
                walk(stmt.body, env, iterations, uncertainty + extra)
            elif isinstance(stmt, tir.BlockRealize):
                condition = integer(stmt.predicate, bindings)
                if condition == 0:
                    return
                extra = () if condition == 1 else ("block_predicate_unknown",)
                env = dict(bindings)
                if len(stmt.iter_values) != len(stmt.block.iter_vars):
                    extra += ("block_binding_mismatch",)
                else:
                    for iv, value in zip(stmt.block.iter_vars, stmt.iter_values):
                        if iv.iter_type != tir.IterVar.DataPar:
                            extra += ("unsupported_block_iterator",)
                        bound = integer(value, bindings)
                        lo = integer(iv.dom.min, bindings) if iv.dom is not None else None
                        size = integer(iv.dom.extent, bindings) if iv.dom is not None else None
                        if bound is None or lo is None or size is None or not lo <= bound < lo + size:
                            extra += ("block_binding_domain_unknown_or_invalid",)
                        env[iv.var] = tir.stmt_functor.substitute(value, bindings)
                walk(stmt.block, env, iterations, uncertainty + extra)
            elif isinstance(stmt, tir.Block):
                extra = ()
                if stmt.init is not None or stmt.match_buffers or stmt.annotations:
                    extra += ("unsupported_block_effects",)
                prior = dict(active_allocations)
                for b in stmt.alloc_buffers:
                    if b.data not in buffers:
                        buffers[b.data] = f"{fname}/buffer{len(buffers)}:{b.data.name}"
                    scope_id = lexical_scopes[stmt]
                    suffix = ",".join(f"{k}={v}" for k, v in iterations)
                    active_allocations[b.data] = {"scope": scope_id, "iterations": iterations,
                        "instance": buffers[b.data] + "@" + scope_id + ("[" + suffix + "]" if suffix else "")}
                if stmt.init is not None:
                    walk(stmt.init, bindings, iterations, uncertainty + extra)
                walk(stmt.body, bindings, iterations, uncertainty + extra)
                active_allocations.clear(); active_allocations.update(prior)
            elif hasattr(stmt, "body"):
                note = "unsupported statement wrapper: " + type(stmt).__name__
                notes.append(note)
                walk(stmt.body, bindings, iterations, uncertainty + (note,))
            else:
                # Unknown statements are barriers to inference, not absent work.
                note = "unhandled statement: " + type(stmt).__name__
                notes.append(note)
                origin = f"{fname}/unknown{len(tasks)}"
                tasks.append(Task(origin, origin, type(stmt).__name__, iteration=iterations,
                                  unknown=(note,), source={"ir": str(stmt)}))
        loop_ids = {}
        def register_loop(node):
            if isinstance(node, tir.For):
                loop_ids[node.loop_var] = f"loop{len(loop_ids)}:{node.loop_var.name}"
        tir.stmt_functor.post_order_visit(func.body, register_loop)
        walk(func.body, {}, (), ())
    graph = diagnose(tasks)
    errors = verify_graph(tasks, graph)
    if errors:
        raise ValueError("; ".join(errors))
    graph.update(status="partial_explanation", diagnostics=sorted(set(notes)), emission_events=records,
                 global_obligations=[{"domain": "SDK_internal_effects", "applies_to": "all_tasks",
                                      "status": "UNKNOWN", "meaning": "missing edges do not establish reorderability"}],
                 resource_basis="observed RV instruction class, not independent physical engines",
                 limits=["finite static instances only; no universal loop proof", "SDK internal effects, configuration capture and memory visibility UNKNOWN",
                         "native per-lane envelopes are conservative; no bank contention model", "no scheduling, synchronization removal, versioning or cost inference"],
                 stages={"input": original.script() if original is not None else "UNKNOWN: input stage not supplied",
                         "before_address": before.script(), "after_address": after.script()})
    counts = Counter(e["domain"] for e in graph["edges"])
    satisfied = sum(e["status"] == "satisfied_by_original_completion" for e in graph["edges"])
    graph["summary"] += (f"\nLogical data constraints: {counts['logical']}; native address constraints: {counts['physical']}; "
                         f"configuration constraints: {counts['configuration']}."
                         f"\nSatisfied by an original scoped completion contract: {satisfied}. "
                         "Other constraints restrict reordering; they do not diagnose the existing program as incorrect."
                         "\nSDK internal effects/capture/visibility remain unknown; no concurrency or performance conclusion.")
    scope = dict(context or {"target": None, "programming_model": "rv", "sdk_id": None,
                             "code_id": digest(records), "runtime_mode": None})
    contract = unknown_contract(scope, sorted({t.operation for t in tasks}))
    for t in tasks:
        contract["instruction_classes"][t.operation] = fact(t.resource, "LIMITED_OBSERVATION",
                                                             ["actual semantic call and emitted RV C fragment"])
    program = program_from_tasks(tasks, scope, obligations=graph["global_obligations"] + notes,
                                 final_wait=any(e["kind"] == "lifecycle" and e.get("position") == "after_function"
                                                and e.get("operation") == "rvt_sync_i" for e in records))
    plan = original_plan(program)
    verification_context = {"domain": "real", "scope": scope, "resources": resource_context(program)}
    result = verify_plan(program, plan, contract, verification_context)
    graph.update(lexical_allocation_stages={"input": input_scopes, "before_address": before_scopes, "after_address": after_scopes},
                 lifecycle=program, plan=plan, capability_contract=contract,
                 verification_context=verification_context, plan_validation=result.as_dict())
    try:
        graph['allocation_use_index']=allocation_use_index(original,before,after,program)
    except Exception as exc:
        graph['allocation_use_index']={'status':'allocation_use_index_unavailable','diagnostics':[type(exc).__name__+': '+str(exc)],'applied_to_IR':False}
    graph["summary"] += "\nFinite original-plan check: " + result.as_dict()["status"] + "; no plan applied."
    return graph


def explain_safely(before, after, events, original=None, context=None):
    try:
        return explain(before, after, events, original, context)
    except Exception as exc:
        return {"schema_version": 1, "mode": "explain", "status": "analysis_failed",
                "reordering_enabled": False, "program_legality": "not_adjudicated",
                "physical_concurrency": "UNKNOWN", "tasks": [], "edges": [],
                "diagnostics": [f"{type(exc).__name__}: {exc}"],
                "summary": "Analysis unavailable; original code generation preserved. No independence conclusion."}
