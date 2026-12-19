# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Private test source for three equal-shape FP16 operators.

Reuse a checked layout only after comparing the actual lowered program, including
the ordered operands. Each operator keeps its own arithmetic and test identity.
This module has no runtime, builder or automatic registration.
"""
import hashlib
import json


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _image(x):
    import tvm
    return tvm.ir.save_json(x)


def _bind(module, operation, source=None):
    from tvm import ir, tir
    gv, = module.functions
    f = module[gv]
    count = 0
    calls = {}

    def post(node):
        nonlocal count
        if not isinstance(node, tir.Call) or not node.op.same_as(ir.Op.get("tir.call_extern")):
            return None
        op, *args = node.args
        _need(op.value in ('tl.tpu.copy', 'tl.tpu.add'), 'outside binary skeleton')
        if op.value == 'tl.tpu.add':
            count += 1
            op = tir.StringImm('tl.tpu.' + operation)
        span = node.span
        if source is not None:
            tag, _, suffix = span.source_name.name.split(':', 2)
            span = ir.Span(ir.SourceName(':'.join((tag, source, suffix))), 1, 1, 1, 1)
        new = tir.Call(node.dtype, node.op, [op, *args], span)
        if source is not None:
            index = int(suffix.split('|')[0])
            _need(index not in calls, 'repeated source')
            calls[index] = new
        return new

    body = tir.stmt_functor.ir_transform(f.body, None, post)
    _need(count == (1 if source is None else 5), 'operation count')
    return ir.IRModule({gv: f.with_body(body)}, attrs=module.attrs), calls


def generate(original, target, op, template, assigned, comparison, domain):
    """Consume a checked four-pair schedule and a fresh operator lowering."""
    from tvm import ir, runtime, _ffi
    from .rv_order import _observe
    _need(op in ('add', 'sub', 'mul') and domain in ('model', 'board'), 'scope')
    typed, _ = _bind(template, op)
    _need(ir.structural_equal(typed, original, map_free_vars=True), 'operator topology')
    select = comparison['pair_subset']
    _need(select['status'] == 'OBSERVED' and select['execution_allowed'] is False, 'policy')
    _need(select['version'] == 'rv-pair-subset-v1' and select['domain'] == 'synthetic_test'
          and select['SDK_wait_binding'] == 'UNBOUND'
          and type(select['H']) is int and select['H'] == 0, 'comparison domain')
    choice, = select['automatic']
    mask = choice['mask']
    _need(mask == '1111' and choice['classes'] == 'FFFF', 'group selection')
    unit = select['units'][mask]
    _need(unit['header']['mask'] == mask and unit['header']['lifetime'] == 'per_group'
          and unit['header']['pool'] == 'synthetic-load-tr-v1:11', 'subset assumptions')
    shadow = comparison['role_comparison']['trial']['shadow']
    _need(_image(assigned) == shadow['schedule_after_address'], 'stale assignment')
    identity = hashlib.sha256(json.dumps(
        [_image(original), _image(assigned), select['binding'], op], separators=(',', ':')
    ).encode()).hexdigest()
    physical, calls = _bind(assigned, op, identity)

    def retag(row):
        item = dict(row)
        if 'span' in item:
            key, _, suffix = item['span'].split(':', 2)
            item['span'] = ':'.join((key, identity, suffix))
        return item

    def emit(m, variant, *args):
        native = _ffi.get_global_func('target.describe.tilelang_rv_binary_comparison_v1')
        value = native(m, target, _image(m), 'rv-binary-comparison-v1', variant, op, domain,
                       *(runtime.convert(x) for x in args))
        return _observe(value)

    events = list(map(retag, shadow['native_descriptor']))
    rows = list(map(retag, unit['instructions']))
    return dict(S=emit(original, 'S', [], [], {}, []),
                G=emit(physical, 'G', events, [calls[i] for i in range(20)], unit['header'], rows),
                physical=_image(physical), provenance=identity, instructions=rows,
                header=unit['header'], events=events)
