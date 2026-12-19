# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Guarded native descriptions. Handles never leave this compiler request."""
from copy import deepcopy
from .rv_contracts import digest
from .rv_native_facts import need
from .rv_order_check import CLOSED, DESCRIPTOR_VERSION, VERSION, validate


def _observe(raw):
    return dict(source=str(raw['source']),
                events=[{str(k):str(v) for k,v in row.items()} for row in raw['events']])


def describe(original, assigned, target, cfg, anchor, ordinary, identity, program):
    import tvm
    validate(cfg)
    image = tvm.ir.save_json(original)
    native = tvm._ffi.get_global_func('target.describe.tilelang_rv_serial_reference_v1')
    ref = _observe(native(original, target, image))
    out = dict(CLOSED, version=cfg['order_study']['version'], reference=ref, control='NOT_REQUESTED',
               root=digest([cfg, anchor, ordinary, identity, image]))
    route = cfg['order_study']['route']
    if route!='reference':
        need('trial' in anchor and assigned is not None, 'no materialized role layout')
        trial = anchor['trial']
        need(tvm.ir.save_json(assigned)==anchor['export']['allocated_ir'],
             'ordered study requires the selected physical assignment')
        out['S_order'] = _variant(assigned,target,trial,anchor['prefix'],out['root'],False,program)
        if route in ('descriptor', 'compare'):
            out['S_desc'] = _variant(assigned, target, trial, anchor['prefix'], out['root'],
                                     False, program, rename=True)
        if route in ('first', 'compare'):
            out['G_pre'] = _variant(assigned,target,trial,anchor['prefix'],out['root'],True,program)
        if 'S_desc' in out:
            from .rv_order_delta import contrast
            out['contrast'] = contrast(anchor, out)
    return out


def _instructions(shadow, commands, groups, prepare, renamed=None, *, late=False):
    order = [r['source'] for r in commands]
    route = ''.join(''.join(str(a[2])+',' for a in r['slots'])+';' for r in commands)
    configs = [e for e in shadow['native_descriptor'] if e['kind']=='configure']
    need(not (prepare and late) and (not (prepare or late) or renamed is None),
         'incompatible order actions')
    header = dict(version=DESCRIPTOR_VERSION if renamed is not None else VERSION,
                  pool=configs[0]['pool'], route=route,
                  variant='S_desc' if renamed is not None else 'G_pre' if prepare else
                  'G_late' if late else 'S_order')
    rows, event = [], 0
    for rank,i in enumerate(order):
        entry = configs[rank]
        first = any(len(group)==2 and group[0]==i for group in groups)
        last = any(len(group)==2 and group[1]==i for group in groups)
        tr = entry['load_tr'] if first or i == renamed or entry['load_tr']=='0' else '9'
        event += 2
        rows.append(dict(rank=str(rank), source=str(i), span=entry['span'], tr=tr,
                         step='rename' if i == renamed else ('late' if late else 'prepare') if first else
                         'join' if last else 'single',
                         wait='-' if first else str(event),
                         prefix='' if first else ','.join(map(str,order[:rank+1]))))
        event += int(not first)
    return header,rows


def _variant(assigned, target, trial, prefix, root, prepare, program, *, rename=False):
    import tvm
    from .rv_mixed_completion import gated, serial_descriptor
    from .rv_shadow_schedule import source_calls
    from .rv_order_text_check import inspect
    shadow = trial['shadow']
    case = trial['staged']['case']
    pairs = [g for g in case['groups'] if len(g)==2]
    need(case['profile']=='P0' and pairs and trial['staged']['status']=='VALID_UNDER_CONTRACT',
         'requires a checked P0 pair')
    groups = []
    for group in case['groups']:
        if prepare and group==pairs[0]:
            groups.append(list(group))
        else:
            groups.extend([i] for i in group)
    original = case
    h,rows = _instructions(shadow, prefix['commands'], groups, prepare,
                           pairs[0][0] if rename else None)
    native = tvm._ffi.get_global_func('target.describe.tilelang_rv_serial_descriptor_v1'
                                     if rename else 'target.describe.tilelang_rv_order_v1')
    calls = source_calls(assigned,shadow['allocated_facts'],program)
    result = _observe(native(assigned,target,shadow['schedule_after_address'],
                      *(tvm.runtime.convert(x) for x in (shadow['native_descriptor'],calls,h,rows))))
    # The phase model consumes the actual printed parameters and waits.
    case,ledger = inspect(shadow,case,h,rows,result)
    need(case['groups']==groups, 'changed physical groups')
    runs = {}
    tests = [('free',[],'read')]
    if prepare:
        tests += [('before_reads',[pairs[0]],'read'),('publish_only',[pairs[0]],'publish')]
    for name,edges,gate in tests:
        record = (serial_descriptor(case, original) if rename else
                  gated(case,edges,gate,prepare=prepare))
        if record['status']=='BOUNDED':
            raise ValueError('BOUNDED phase exploration: '+str(record['reason']))
        need(record['status']=='VALID_UNDER_CONTRACT', 'invalid phase relation')
        runs[name] = record
    return dict(CLOSED, header=h, instructions=rows, native=result, ledger=ledger, runs=runs,
                binding=digest([root,h,rows,result,ledger,runs]))
