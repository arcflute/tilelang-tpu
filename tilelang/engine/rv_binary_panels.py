# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Opt-in single-core RV panel comparison. Never used for normal lowering."""

from .rv_binary_comparison import _bind, _image, _need
from .rv_contracts import digest
from .rv_pair_subset import _choose, _instructions


def groups_for(program, plan, policy):
    """Check issue order and drains independently of the search score."""
    _need(plan['compiler_only'] is True and plan['applied_to_IR'] is False
          and plan['program_digest'] == digest(program), 'plan origin')
    tasks = program['tasks']
    ids = {t['name']: i for i, t in enumerate(tasks)}
    _need(len(ids) == len(tasks) == 16, 'panel cardinality')
    order, groups, batch = [], [], []
    configured = None
    for event in plan['events']:
        if event['kind'] == 'configure':
            _need(configured is None, 'double configuration')
            _need(event['task'] in ids, 'unknown configuration')
            configured = ids[event['task']]
        elif event['kind'] == 'issue':
            _need(event['task'] in ids, 'unknown issue')
            i = ids[event['task']]
            _need(i == configured and i not in order, 'issue binding')
            configured = None
            batch.append(i)
            order.append(i)
        else:
            _need(event['kind'] == 'wait' and event['rule'] == 'all' and configured is None
                  and event['covers'] == [tasks[i]['name'] for i in order], 'wait prefix')
            _need(len(batch) == 1 or (len(batch) == 2 and batch[0] % 4 == 0 and
                                      batch[0] == batch[1] + 2), 'independent pair')
            groups.append(batch)
            batch = []
    _need(not batch and configured is None and sorted(order) == list(range(16)), 'drain')
    # Each complete four-command tile may advance only its next A load.
    baseline = list(range(len(tasks)))
    for g in groups:
        if len(g) == 2:
            baseline.remove(g[0])
            baseline.insert(baseline.index(g[1]), g[0])
    _need(order == baseline, 'unrelated reorder')
    pairs = [g[0] for g in groups if len(g) == 2]
    _need(all(type(n) is int for n in plan['load_tr'].values())
          and pairs == [4, 8, 12] and plan['load_tr'] == {tasks[i]['name']: 11 for i in pairs},
          'one spare per group')
    _need(type(policy['credits']) is int and type(policy['uses']) is int
          and len(policy['sites']) == len(pairs) and policy['lifetime'] == 'per_group'
          and policy['uses'] == len(pairs) and policy['credits'] == 2 and all(
              all(s[k] is True for k in ('progress', 'disjoint_state', 'late_write_safe'))
              and s['edge'] == 'free' for s in policy['sites']), 'experiment assumptions')
    selection = _choose(policy)
    _need(selection['mask'] == '1' * len(pairs), 'no serial fallback')
    return groups, selection


def _inner(mod, count):
    from tvm import tir
    gv, = mod.functions
    f = mod[gv]
    stmt, loops = f.body, []
    _need(len(f.params) == 3 and bool(f.attrs['tir.noalias']), 'panel ABI')
    for n in count:
        _need(isinstance(stmt, tir.For) and int(stmt.min) == 0 and int(stmt.extent) == n
              and int(stmt.kind) == 0, 'serial panel loop')
        loops.append(stmt.loop_var)
        stmt = stmt.body
    locals_ = set()
    for _ in range(3):
        _need(isinstance(stmt, tir.Allocate) and str(stmt.dtype) == 'float16'
              and list(map(int, stmt.extents)) == [64, 512] and int(stmt.condition) == 1,
              'tile allocation')
        var, stmt = stmt.buffer_var, stmt.body
        pointer = var.type_annotation
        _need(isinstance(stmt, tir.DeclBuffer) and var.same_as(stmt.buffer.data)
              and pointer.storage_scope == 'shared.dyn' and str(pointer.element_type.dtype) == 'float16',
              'local pointer')
        locals_.add(stmt.buffer)
        stmt = stmt.body
    _need(isinstance(stmt, tir.SeqStmt) and len(stmt.seq) == 4, 'tile operations')
    _need(all(isinstance(s, tir.Evaluate) for s in stmt.seq), 'statement')
    return gv, f, loops, [s.value for s in stmt.seq], locals_


def generate(full, original, target, op, template, program, plan, policy):
    """Bind a finite four-tile plan to all rows of one checked full-size lowering."""
    import tvm
    from tvm import tir, ir, arith
    from .phase import AssignTPUAddresses
    from .rv_order import _observe
    from .rv_shadow_schedule import native_events
    from .rv_shadow_storage import _problem

    _need(op in ('add', 'sub', 'mul'), 'binary only')
    typed, _ = _bind(template, op)
    _need(ir.structural_equal(typed, original, map_free_vars=True), 'operator topology')
    groups, selection = groups_for(program, plan, policy)
    gv, f, (col,), source, inner_slots = _inner(original, [4])
    _, outer, (row, block), wide, outer_slots = _inner(full, [32, 4])
    analyzer = arith.Analyzer()
    _need(ir.structural_equal(f.attrs['target'], outer.attrs['target']), 'target mismatch')
    panels = [(f, 64, 0, col, source, inner_slots), (outer, 2048, row, block, wide, outer_slots)]
    for fn, height, r, c, seq, local in panels:
        roles = {}
        for call, kind, names, modes in zip(seq, ('copy', 'copy', op, 'copy'),
                                             ('Ax', 'By', 'zxy', 'zC'), ('12', '12', '211', '12')):
            _need(call.op.name == 'tir.call_extern' and call.args[0].value == 'tl.tpu.'+kind
                  and len(call.args) == len(names)+1, 'operator')
            for reg, name, mode in zip(call.args[1:], names, modes):
                _need(isinstance(reg, tir.Call) and reg.op.name == 'tl.region'
                      and isinstance(reg.args[0], tir.BufferLoad), 'tensor region')
                view = reg.args[0]
                b = view.buffer
                glob = name.isupper()
                _need(b.same_as(roles.setdefault(name, b)) and b.dtype == 'float16'
                      and [int(x) for x in b.shape] == ([height, 2048] if glob else [64, 512])
                      and b.scope() == ('global' if glob else 'shared.dyn') and not b.strides
                      and int(b.elem_offset) == 0 and len(view.indices) == 2
                      and list(map(int, reg.args[1:])) == [int(mode), 64, 512], 'rectangle')
                if glob:
                    _need(fn.buffer_map[fn.params['ABC'.index(name)]].same_as(b), 'argument')
                else:
                    _need(b in local, 'undeclared local')
                for ix, expected in zip(view.indices, (r*64, c*512) if glob else (0, 0)):
                    _need(int(analyzer.simplify(ix - expected)) == 0, 'row stride or column')
        _need(len({b.data for b in roles.values()}) == 6, 'aliased arguments')
    identity = digest([_image(full), _image(original), program, plan, policy, op])
    events = native_events(program, plan, 'rv-shadow-source:'+identity+':')
    config = [e for e in events if e['kind'] == 'configure']
    slots, live, accesses, body = {}, {}, [], []
    issued = {}
    for group in groups:
        occupied = set()
        for i in group:
            task = program['tasks'][i]
            node = source[i % 4]
            bind = plan['bindings'][task['name']]
            _need(len(bind) == len(task['accesses']) == len(node.args)-1, 'operand count')
            args, refs = [node.args[0]], []
            for key, reg, access in zip(bind, node.args[1:], task['accesses']):
                view = reg.args[0]
                b = view.buffer
                indices = [analyzer.simplify(tir.stmt_functor.substitute(
                    x, {col: tir.const(i // 4, col.dtype)})) for x in view.indices]
                obj = plan['allocations'][key]
                _need(obj['object'] == access['storage'] and not access['may_alias']
                      and access['mode'] == int(reg.args[1]) and
                      list(map(list, access['region'])) == [[int(x), int(x)+n] for x, n in zip(indices, (64, 512))],
                      'graph rectangle')
                if b.scope() != 'global':
                    info = obj['native']
                    _need(info['lanes'] == 64 and info['bytes_per_lane'] == 1024, 'lane storage')
                    sid = (b.data.name, obj['version'])
                    _need(sid not in occupied, 'slot overlap in group')
                    occupied.add(sid)
                    if access['mode'] == 2:
                        _need(sid not in live, 'early overwrite')
                        live[sid] = key
                    else:
                        _need(live.pop(sid, None) == key, 'producer or version')
                    if sid not in slots:
                        name = 'panel_slot' + str(len(slots))
                        var = tir.Var(name, ir.PointerType(ir.PrimType(b.dtype), b.scope()))
                        slots[sid] = tir.decl_buffer(b.shape, b.dtype, name=name, data=var)
                    b = slots[sid]
                    refs.append(b.name)
                args.append(tir.Call(reg.dtype, reg.op, [tir.BufferLoad(b, indices), *reg.args[1:]]))
            event = config[len(body)]
            _need(int(event['source_ordinal']) == i, 'emission rank')
            span = ir.Span(ir.SourceName(event['span']), 1, 1, 1, 1)
            body.append(tir.Evaluate(tir.Call(node.dtype, node.op, args, span)))
            accesses.append(refs)
            issued[i] = dict(kind='load' if i % 4 < 2 else 'other',
                             descriptors=[{}, dict(descriptor_args=[event['load_tr']])])
    _need(not live and len(slots) == 4, 'panel exit')
    stmt = tir.SeqStmt(body)
    for b in reversed(list(slots.values())):
        stmt = tir.Allocate(b.data, b.dtype, b.shape, tir.const(True, 'bool'), tir.DeclBuffer(b, stmt))
    fn = f.with_body(stmt)
    for key in f.attrs.keys():
        if str(key).startswith('tilelang.tpu.lmem.'):
            fn = fn.without_attr(key)
    scheduled = ir.IRModule({gv: fn}, attrs=original.attrs)
    with tvm.transform.PassContext(config={'tl.AddressAssignEmitProblem': True}):
        greedy = AssignTPUAddresses(scheduled, target)
    problem = _problem(greedy)
    bank = problem['bank_size']
    _need(problem['buffer_count'] == 4 and problem['bank_count'] == 16 and bank == 16384
          and problem['capacity'] == 16*bank and all(x['size'] == 1024 for x in problem['buffers']),
          'bank geometry')
    # Replay the four simultaneously live roles on disjoint native banks.
    replay = [i * bank for i in range(len(slots))]
    with tvm.transform.PassContext(config={'tl.AddressAssignEmitProblem': True,
                                          'tl.AddressAssignPolicy': 'replay',
                                          'tl.AddressAssignReplayAddresses': ','.join(map(str, replay))}):
        assigned = AssignTPUAddresses(scheduled, target)
    attrs = assigned[gv].attrs
    address = {x['name']: int(attrs['tilelang.tpu.lmem.address.'+x['name']])
               for x in problem['buffers']}
    _need(list(address.values()) == replay and _problem(assigned) == problem, 'native replay')
    commands = [dict(slots=[(name, 1024, address[name]) for name in refs]) for refs in accesses]
    case = dict(groups=groups, credits=policy['credits'], issued=issued)
    header, rows = _instructions({'shadow': {'native_descriptor': events}},
                                 selection['mask'], commands, case)
    calls = {}

    def collect(x):
        if isinstance(x, tir.Evaluate):
            calls[int(x.value.span.source_name.name.split(':')[2].split('|')[0])] = x.value

    tir.stmt_functor.post_order_visit(assigned[gv].body, collect)
    native = tvm._ffi.get_global_func('target.describe.tilelang_rv_binary_comparison_v2')
    result = dict(identity=identity, selection=selection, groups=groups, events=events, rows=rows,
                  problem=problem, addresses=address, commands=commands, header=header,
                  panel=_image(original), full=_image(full), assigned=_image(assigned),
                  greedy=_image(greedy), policy=policy, execution_allowed=False)
    for domain in ('board', 'model'):
        result[domain] = {}
        for variant in ('S', 'G'):
            m, data = (original, ([], [], {}, [])) if variant == 'S' else (
                assigned, (events, [calls[i] for i in range(16)], header, rows))
            raw = native(m, target, _image(m), 'rv-binary-comparison-v2', variant, op, domain,
                         *(tvm.runtime.convert(x) for x in data))
            result[domain][variant] = _observe(raw)
    return result
