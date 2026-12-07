# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Real TIR adapter/control negatives (fixtures, not full codegen results)."""
from rv_offline import setup
T, tvm, lower, WORK, IDENTITY = setup()
from tilelang.engine.tpu_rv_effects import explain_safely
import json

ir, tir = tvm.ir, tvm.tir
src = tir.decl_buffer((8, 4), 'float16', name='source')
dst = tir.decl_buffer((4, 4), 'float16', name='local', scope='shared.dyn')
i = tir.Var('i', 'int32')
v = tir.Var('v', 'int32')

def call(index=0):
    def region(buf, mode, first):
        return tir.call_intrin('handle', ir.Op.get('tl.region'), tir.BufferLoad(buf, [first, 0]), mode, 1, 4)
    return tir.Evaluate(tir.call_extern('handle', 'tl.tpu.copy', region(src, 1, index), region(dst, 2, 0)))

def allocate(body):
    return tir.Allocate(dst.data, 'float16', [4, 4], tir.const(True, 'bool'), body)

def analyze(body):
    f = tir.PrimFunc([src.data], body, buffer_map={src.data: src}).with_attr('global_symbol', 'fixture')
    mod = tvm.IRModule({'fixture': f})
    events = [{'kind':'operation','task_id':'fixture/t0','operation':'tl.tpu.copy','emitted_c':''},
              {'kind':'allocation','buffer':dst.data.name,'address':'0','bytes_per_lane':'64','lanes':'64',
               'alignment':'64','bank_bytes':'16384','bank_count':'16','layout':'native_shape4_hw_aligned_per_lane'}]
    g = explain_safely(mod, mod, events, mod)
    assert g['status'] == 'partial_explanation', g
    return g

results = {}
g = analyze(allocate(tir.For(i, 0, 2, tir.ForKind.SERIAL, call(i))))
local_ids = [t['accesses'][1]['storage'] for t in g['tasks']]
assert len(set(local_ids)) == 1
assert all(t['accesses'][1]['native']['input_lexical_scope'] for t in g['tasks'])
results['outside_loop_one_object'] = g

g = analyze(tir.For(i, 0, 2, tir.ForKind.SERIAL, allocate(call(i))))
assert len({t['accesses'][1]['storage'] for t in g['tasks']}) == 2
assert len({t['accesses'][1]['native']['address'] for t in g['tasks']}) == 1
assert any(e['domain']=='physical' and e['distance'] == (('loop0:i',1),) for e in g['edges'])
results['inside_loop_distinct_instances_same_address'] = g

for label, kind in [('parallel',tir.ForKind.PARALLEL),('vectorized',tir.ForKind.VECTORIZED)]:
    g = analyze(allocate(tir.For(i, 0, 2, kind, call(i))))
    assert any('unsupported_loop_semantics' in t['unknown'] for t in g['tasks'])
    assert g['plan_validation']['status'] == 'UNKNOWN'
    results[label] = g
for label, extent in [('dynamic',i),('budget',9)]:
    j=tir.Var('j','int32')
    g=analyze(allocate(tir.For(j,0,extent,tir.ForKind.SERIAL,call(j))))
    assert any('unknown_or_large_loop_relation' in t['unknown'] for t in g['tasks'])
    results[label]=g

iv = tir.IterVar(ir.Range.from_min_extent(0, 8), v, tir.IterVar.DataPar, '')
block = tir.Block([iv], [], [], 'bound', call(v))
g = analyze(allocate(tir.BlockRealize([2], True, block)))
assert g['tasks'][0]['accesses'][0]['region'] == ((2,3),(0,4))
assert not any('block_binding' in u for t in g['tasks'] for u in t['unknown'])
results['block_binding_substituted'] = g
g = analyze(allocate(tir.BlockRealize([2], False, block)))
assert not g['tasks']
results['false_block_predicate_no_task'] = g
g = analyze(allocate(tir.BlockRealize([2], i > 0, block)))
assert 'block_predicate_unknown' in g['tasks'][0]['unknown']
results['unknown_block_predicate'] = g
g = analyze(allocate(tir.BlockRealize([10], True, block)))
assert 'block_binding_domain_unknown_or_invalid' in g['tasks'][0]['unknown']
results['out_of_domain_block_binding'] = g

red = tir.IterVar(ir.Range.from_min_extent(0,8),v,tir.IterVar.CommReduce,'')
g = analyze(allocate(tir.BlockRealize([2], True, tir.Block([red],[],[],'reduction',call(v)))))
assert 'unsupported_block_iterator' in g['tasks'][0]['unknown']
results['reduction_not_serialized_silently'] = g

g = analyze(allocate(tir.AttrStmt(i,'unknown_attr',1,call())))
assert any('unsupported statement wrapper' in u for t in g['tasks'] for u in t['unknown'])
results['unknown_wrapper'] = g
g = analyze(allocate(tir.While(i>0,call())))
assert any('unsupported statement wrapper' in u for t in g['tasks'] for u in t['unknown'])
results['while'] = g

for name, graph in results.items():
    (WORK/(name+'.json')).write_text(json.dumps(graph,indent=2)+'\n')
(WORK/'results.json').write_text(json.dumps({'adapter_fixture_cases':list(results), 'full_codegen_cases':0,
                                           'device_execution':0, 'cmodel_execution':0},indent=2)+'\n')
(WORK/'identity.json').write_text(json.dumps(IDENTITY,indent=2)+'\n')
print('adapter fixtures passed:',len(results))
