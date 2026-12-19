# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Describe one post-issue Add setup. No runtime module or launch path."""
from copy import deepcopy

from .rv_contracts import digest
from .rv_late_model_check import VERSION, audit, inspect, validate_request
from .rv_native_facts import need
from .rv_order import _instructions, _observe
from .rv_order_check import CLOSED


def _emit(mod, target, image, events, calls, header, rows):
    import tvm
    native = tvm._ffi.get_global_func('target.describe.tilelang_rv_late_model_test_v1')
    return _observe(native(mod, target, image, *(tvm.runtime.convert(x)
                                                for x in (events, calls, header, rows))))


def describe(target, mod, roots):
    import tvm
    from .rv_shadow_schedule import source_calls
    from .rv_shadow_schedule_check import read_schedule

    _, spec, cfg, anchor, order, _ = roots
    validate_request(cfg)
    trial = anchor['trial']
    shadow = trial['shadow']
    image = shadow['schedule_after_address']
    need(tvm.ir.save_json(mod) == image, 'stale role assignment')
    facts = read_schedule(mod, shadow['reference_facts'], spec['program'], shadow['rebound_plan'])
    calls = source_calls(mod, facts, spec['program'])
    groups = trial['staged']['case']['groups']
    need(order['contrast']['late'] == 'ONE_WAIT_BOUNDARY', 'missing serial control')
    header, rows = _instructions(shadow, anchor['prefix']['commands'], groups, False, late=True)
    header['version'] = VERSION
    native = _emit(mod, target, image, shadow['native_descriptor'], calls, header, rows)
    need(tvm.ir.save_json(mod) == image, 'changed assignment')
    return dict(header=header, instructions=rows, native=native)


def checked(target, mod, roots):
    """Keep the serial comparison and ordinary kernel on every local refusal."""
    closed = dict(CLOSED, version=VERSION, SAFE_TO_RUN=False)
    if len(roots[1]['program']['tasks']) != 8:
        return dict(closed, status='UNSUPPORTED', reason='requires two complete tiles')
    try:
        key = digest(roots)
        raw = describe(target, mod, deepcopy(roots))
        check = inspect(roots, raw)
        result = dict(closed, root=key, status='OBSERVED', unit=raw, check=check,
                      binding=digest([key, raw, check]))
        audit(roots, result)
        return deepcopy(result)
    except Exception as exc:
        return dict(closed, status='BOUNDED' if isinstance(exc, TimeoutError) else 'INVALID',
                    reason=type(exc).__name__ + ': ' + str(exc)[:220])
