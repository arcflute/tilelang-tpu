# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Restore source order *after* role selection, retaining the selected owners."""
from copy import deepcopy

from .rv_contracts import digest
from .rv_native_facts import need
from .rv_order_check import CLOSED
from .rv_order_layout_check import VERSION, evidence


def _restore(shadow, program):
    import tvm
    from tvm import tir

    mod = tvm.ir.load_json(shadow['schedule_before_address'])
    gv, f = next(iter(mod.functions.items()))
    sequence = shadow['scheduled_facts']['source_tasks']
    tasks = [op['name'] for op in program['tasks']]
    need(len(sequence) == len(set(sequence)) == len(tasks) and set(sequence) == set(tasks),
         'source task bijection')
    # Move entire Evaluate nodes. The original source spans travel with the calls.
    def restore(node):
        if isinstance(node, tir.SeqStmt):
            need(len(node.seq) == len(sequence) and all(isinstance(x, tir.Evaluate) for x in node.seq),
                 'expected a flat materialized program')
            by_task = dict(zip(sequence, node.seq))
            return tir.SeqStmt([by_task[name] for name in tasks])
    body = tir.stmt_functor.ir_transform(f.body, None, restore, ['tir.SeqStmt'])
    return tvm.IRModule({gv: f.with_body(body)}, attrs=mod.attrs)


def _plan(shadow, program):
    from .rv_shadow_schedule import native_events
    q = deepcopy(shadow['rebound_plan'])
    del q['load_tr']
    previous = next(e for e in q['events'] if e['kind'] == 'wait')
    q['events'] = []
    prefix = []
    for task in program['tasks']:
        name = task['name']
        prefix.append(name)
        q['events'].extend([dict(kind='configure', task=name), dict(kind='issue', task=name),
                            dict(previous, covers=prefix[:], requested_tasks=[name],
                                 reasons=[dict(reason='serial_layout')])])
    events = native_events(program, q)
    identities = {e['task']: e for e in shadow['native_descriptor'] if e['kind'] == 'configure'}
    for event in events:
        if event['kind'] != 'wait':
            old = identities[event['task']]
            event.update(pool=old['pool'], span=old['span'],
                         load_tr='0' if old['load_tr'] == '0' else '9')
    return q, events


def describe(target, spec, anchor, ordered, cfg, charge, capture, *, keep=None):
    import tvm
    from .phase import AssignTPUAddresses
    from .rv_shadow_schedule import source_calls
    from .rv_shadow_schedule_check import read_schedule, check_events
    from .rv_order import _instructions, _observe

    p = spec['program']
    s = anchor['trial']['shadow']
    module = _restore(s, p)
    charge['restored'] += 1
    q, events = _plan(s, p)
    proof = check_events(p, q, spec['contract'], spec['context'])
    need(proof['status'] == 'VALID_UNDER_CONTRACT', 'unverified source-order plan')
    addresses = s['actual_addresses']
    before = tvm.ir.save_json(module)
    flags = {'tl.AddressAssignPolicy': 'replay', 'tl.AddressAssignEmitProblem': True,
             'tl.AddressAssignReplayAddresses': ','.join(map(str, addresses))}
    need(charge['replays'] == 0 and anchor['replays'] < 4, 'layout replay budget')
    with tvm.transform.PassContext(config=flags):
        charge['replays'] += 1
        assigned = AssignTPUAddresses(module, target)
    after = tvm.ir.save_json(assigned)
    facts = read_schedule(assigned, s['reference_facts'], p, s['rebound_plan'])
    calls = source_calls(assigned, facts, p)
    commands = sorted(anchor['prefix']['commands'], key=lambda op: op['source'])
    header, rows = _instructions(dict(native_descriptor=events), commands,
                                 [[i] for i in range(len(commands))], False)
    header.update(version=VERSION, variant='S_layout')
    native = tvm._ffi.get_global_func('target.describe.tilelang_rv_serial_layout_v1')
    charge['native'] += 1
    observed = _observe(native(assigned, target, after, *(tvm.runtime.convert(x)
                        for x in (events, calls, header, rows))))
    material = dict(plan=q, events=events, header=header, instructions=rows,
                    before=before, after=after, native=observed)
    capture(digest(material))
    facts = evidence(spec, anchor, ordered, cfg, material)
    if keep is not None:
        keep(assigned)
    return dict(CLOSED, version=VERSION, status='OBSERVED', material=material, evidence=facts,
                binding=digest([spec, anchor, ordered, cfg, material, facts]))
