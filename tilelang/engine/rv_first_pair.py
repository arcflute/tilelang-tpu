# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""One test-only comparison on the original assigned role module."""
from copy import deepcopy

from .rv_contracts import digest
from .rv_first_pair_check import VERSION, audit, examine, validate_request
from .rv_native_facts import need
from .rv_order_check import CLOSED


def _emit(target, mod, image, table, calls, header, rows):
    import tvm
    from .rv_order import _observe
    fn = tvm._ffi.get_global_func('target.describe.tilelang_rv_first_pair_test_v1')
    return _observe(fn(mod, target, image, *(tvm.runtime.convert(x) for x in
                                            (table, calls, header, rows))))


def describe(target, mod, *roots):
    """No second address search, compilation, linkage or execution here."""
    import tvm
    from .rv_shadow_schedule import source_calls
    from .rv_shadow_schedule_check import read_schedule

    result = dict(CLOSED, version=VERSION, SAFE_TO_RUN=False)
    try:
        frozen = digest(roots)
        _, spec, cfg, anchor, order, _ = roots
        validate_request(cfg)
        if len(spec['program']['tasks']) != 8 or order['contrast']['late'] != 'ONE_WAIT_BOUNDARY':
            return dict(result, status='UNSUPPORTED', reason='requires two tiles and one pair')
        shadow = anchor['trial']['shadow']
        image = shadow['schedule_after_address']
        need(tvm.ir.save_json(mod) == image, 'wrong test assignment')
        facts = read_schedule(mod, shadow['reference_facts'], spec['program'], shadow['rebound_plan'])
        calls = source_calls(mod, facts, spec['program'])
        units = {}
        for label in ('S_desc', 'G_late', 'G_pre'):
            entry = order['S_desc' if label == 'S_desc' else 'G_pre']
            header = dict(entry['header'], variant=label)
            rows = deepcopy(entry['instructions'])
            if label == 'G_late':
                for row in rows:
                    if row['step'] == 'prepare':
                        row['step'] = 'late'
            actual = _emit(target, mod, image, deepcopy(shadow['native_descriptor']),
                           calls, deepcopy(header), deepcopy(rows))
            need(tvm.ir.save_json(mod) == image, 'mutated native assignment')
            raw = dict(header=header, instructions=rows, native=actual)
            units[label] = dict(raw, check=examine(roots, label, raw))
        out = dict(result, status='OBSERVED', root=frozen, units=units, binding=digest([frozen, units]))
        audit(roots, out)
        need(digest(roots) == frozen, 'test request changed')
        return deepcopy(out)
    except Exception as exc:
        return dict(result, status='BOUNDED' if isinstance(exc, TimeoutError) else 'INVALID',
                    reason=type(exc).__name__ + ': ' + str(exc)[:240])
