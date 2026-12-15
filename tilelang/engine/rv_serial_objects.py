# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Static model object inputs from two independently allocated singleton schedules."""
from copy import deepcopy

from .rv_contracts import digest
from .rv_native_facts import need
from .rv_order_check import CLOSED, ET_REL_VERSION, MODEL_UNIT_VERSION, validate


def _events(data, rows):
    # Preserve spans from the role plan. Covers is a set, prefix an ordered list.
    by_source = {e['source_ordinal']: e for e in data['events'] if e['kind'] == 'issue'}
    seen, out = set(), []
    for rank, row in enumerate(rows):
        op = dict(by_source[row['source']], node_index=str(rank))
        seen.add(int(row['source']))
        out.extend([dict(op, kind='configure'), op,
                    dict(data['events'][len(out)+2], covers=','.join(map(str, sorted(seen))))])
    return out


def _emit(target, module, image, events, calls, entry):
    import tvm
    from .rv_order import _observe
    native = tvm._ffi.get_global_func('target.describe.tilelang_rv_serial_et_rel_v1')
    return _observe(native(module, target, image, *(tvm.runtime.convert(x) for x in
                    (events, calls, entry['header'], entry['instructions']))))


def _emit_model(target, module, image, events, calls, entry):
    import tvm
    from .rv_order import _observe
    native = tvm._ffi.get_global_func('target.describe.tilelang_rv_serial_model_test_v1')
    return _observe(native(module, target, image, *(tvm.runtime.convert(x) for x in
                    (events, calls, entry['header'], entry['instructions']))))


def describe_pair(target, assigned, kept, spec, cfg, anchor, ordered, layout, identity):
    return _describe(target, assigned, kept, spec, cfg, anchor, ordered, layout, identity,
                     ET_REL_VERSION, _emit)


def describe_model_pair(target, assigned, kept, spec, cfg, anchor, ordered, layout, identity):
    """Return two new test translation units. No linker or runtime is involved."""
    return _describe(target, assigned, kept, spec, cfg, anchor, ordered, layout, identity,
                     MODEL_UNIT_VERSION, _emit_model)


def _describe(target, assigned, kept, spec, cfg, anchor, ordered, layout, identity, version, emit):
    """Called only after both old descriptions have passed their independent audits."""
    import tvm
    from .rv_shadow_schedule import source_calls
    from .rv_shadow_schedule_check import read_schedule
    from .rv_serial_objects_check import inspect

    result = dict(CLOSED, version=version, SAFE_TO_RUN=False)
    if layout['status'] != 'OBSERVED':
        return dict(result, status=layout['status'], reason='serial layout unavailable')
    try:
        validate(cfg)
        need(cfg['order_study']['version'] == version, 'serial request purpose')
        program = spec['program']
        if len(program['tasks']) != 8:
            return dict(result, status='UNSUPPORTED', reason='two full tiles required')
        need(len(kept) == 1 and ordered['control'] == 'NOT_REQUESTED', 'serial module scope')
        roots = spec, cfg, anchor, ordered, layout, identity
        frozen = digest(roots)
        s = anchor['trial']['shadow']
        data = layout['result']['material']
        pair = {}
        for key, mod, image, entry in (
                ('S_layout', kept[0], data['after'], data),
                ('S_order', assigned, s['schedule_after_address'], ordered['S_order'])):
            need(tvm.ir.save_json(mod) == image, 'stale serial assignment')
            facts = read_schedule(mod, s['reference_facts'], program, s['rebound_plan'])
            calls = source_calls(mod, facts, program)
            table = _events(data, entry['instructions'])
            actual = emit(target, mod, image, table, calls, deepcopy(entry))
            need(digest(roots) == frozen and tvm.ir.save_json(mod) == image,
                 'serial inputs changed during observation')
            proof = inspect(entry, actual, table, facts['function'], version)
            pair[key] = dict(native=actual, events=table, check=proof, assignment=digest(image))
        return dict(result, status='OBSERVED', pair=deepcopy(pair), root=frozen,
                    binding=digest([frozen, pair]))
    except Exception as exc:
        return dict(result, status='BOUNDED' if isinstance(exc, TimeoutError) else 'INVALID',
                    reason=type(exc).__name__ + ': ' + str(exc)[:300])
