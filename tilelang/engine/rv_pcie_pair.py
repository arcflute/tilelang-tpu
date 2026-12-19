# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Optional PCIe device sources for one existing, verified role assignment."""
from copy import deepcopy

from .rv_contracts import digest
from .rv_native_facts import need
from .rv_order import _instructions, _observe
from .rv_order_check import CLOSED
from .rv_pcie_pair_check import PURPOSE, VERSION, audit, inspect, validate_request


def _emit(mod, target, image, events, calls, header, rows):
    import tvm
    fn = tvm._ffi.get_global_func('target.describe.tilelang_rv_pcie_pair_v1')
    return _observe(fn(mod, target, image, *(tvm.runtime.convert(x)
                                            for x in (events, calls, header, rows))))


def describe(target, mod, roots):
    import tvm
    from .rv_shadow_schedule import source_calls
    from .rv_shadow_schedule_check import read_schedule

    _, spec, cfg, anchor, order, _, _ = roots
    validate_request(cfg)
    trial = anchor['trial']
    shadow = trial['shadow']
    image = shadow['schedule_after_address']
    need(tvm.ir.save_json(mod) == image, 'wrong assignment')
    facts = read_schedule(mod, shadow['reference_facts'], spec['program'], shadow['rebound_plan'])
    calls = source_calls(mod, facts, spec['program'])
    groups = trial['staged']['case']['groups']
    late = _instructions(shadow, anchor['prefix']['commands'], groups, False, late=True)
    serial = order['S_desc']
    units = {}
    for head, rows in ((serial['header'], serial['instructions']), late):
        header = dict(head, version=VERSION, purpose=PURPOSE)
        raw = _emit(mod, target, image, shadow['native_descriptor'], calls, header, rows)
        units[head['variant']] = dict(header=header, instructions=rows, native=raw)
    need(tvm.ir.save_json(mod) == image, 'mutated assignment')
    return units


def checked(target, mod, roots):
    closed = dict(CLOSED, version=VERSION, SAFE_TO_RUN=False)
    try:
        key = digest(roots)
        units = describe(target, mod, deepcopy(roots))
        check = inspect(roots, units)
        result = dict(closed, root=key, status='OBSERVED', units=units, check=check,
                      binding=digest([key, units, check]))
        audit(roots, result)
        return result
    except Exception as exc:
        return dict(closed, status='BOUNDED' if isinstance(exc, TimeoutError) else 'INVALID',
                    reason=type(exc).__name__ + ': ' + str(exc)[:220])
