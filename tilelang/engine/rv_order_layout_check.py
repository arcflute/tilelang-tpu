# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent consumer of a serial layout comparison and its sealed S_order."""
from collections import Counter
from copy import deepcopy

from .rv_contracts import digest
from .rv_descriptor_check import check_native
from .rv_mapping_types import wire_equal
from .rv_native_facts import _Graph, need, read_assignment
from .rv_order_check import CLOSED
from .rv_shadow_check import check_addresses
from .rv_shadow_schedule_check import MIXED_GUARD, check_relation, check_events, span_prefix

VERSION = 'rv-serial-layout-v1'


def _check_spans(image, tags):
    graph = _Graph(image)
    locations = [n['attrs'] for n in graph.nodes if n['type_key'] == 'Span']
    need(len(locations) == len(tags) and all(
        set(row) == {'source_name', 'line', 'end_line', 'column', 'end_column'}
        and all(v == '1' for k, v in row.items() if k != 'source_name') for row in locations),
        'noncanonical source coordinate')
    return graph


def _allocation(spec, shadow, data):
    p, c, x = (spec[k] for k in ('program', 'contract', 'context'))
    ref = shadow['reference_facts']
    q = data['plan']
    old = deepcopy(shadow['rebound_plan'])
    old.pop('load_tr')
    prefix = []
    wait = next(e for e in old['events'] if e['kind'] == 'wait')
    old['events'] = []
    for op in p['tasks']:
        prefix.append(op['name'])
        for kind in ('configure', 'issue'):
            old['events'].append(dict(kind=kind, task=op['name']))
        old['events'].append(dict(wait, covers=list(prefix), requested_tasks=prefix[-1:],
                                  reasons=[{'reason':'serial_layout'}]))
    need(wire_equal(old, q), 'changed source binding or incomplete prefix')
    check_native(p, q, c, x, data['events'], span_prefix(ref, p))
    proof = check_events(p, q, c, x)
    need(proof['status'] == 'VALID_UNDER_CONTRACT', 'invalid serial dependencies')
    tags = [e['span'] for e in data['events'] if e['kind'] == 'issue']
    before = _check_spans(data['before'], tags)
    _check_spans(data['after'], tags)
    fn, attrs, name = before.function()
    need(name == ref['function'] and not any(k.startswith('tilelang.tpu.lmem.') for k in attrs),
         'unexpected preassignment')
    before.uses(fn, ref, tags)
    facts = dict(ref, IR_digest=digest(data['after']), source_tasks=prefix)
    problem, pos = read_assignment(data['after'], facts, tags)
    binding = dict(IR_digest=facts['IR_digest'], plan_digest=digest(q),
                   source_tasks=prefix, waits=proof['waits'])
    relation = check_relation(ref, facts, p, q, c, x, binding)
    need(relation['status'] == 'VALID_UNDER_CONTRACT', 'source routing')
    owners = shadow['storage_reference']['storage_check']['slot_to_owner']
    check = check_addresses(problem, pos, facts, owners, shadow['allocation_limits'])
    need(check['status'] == 'VALID_UNDER_CONTRACT' and wire_equal(pos, shadow['actual_addresses']),
         'role layout changed')
    for b, old_buf in zip(problem['buffers'], shadow['native_problem']['buffers']):
        need((b['name'], b['size']) == (old_buf['name'], old_buf['size']), 'owner size')
    return facts, problem, pos, binding, check


def _packets(source, log, fn):
    need(source.startswith(MIXED_GUARD) and source.isascii(), 'missing unconditional guard')
    offset = source.index('void '+fn+'(')
    seq = [s for s in log if s['kind'] == 'order_segment']
    parts = {}
    start = offset + int(seq[0]['begin'])
    end = start
    for i, seg in enumerate(seq):
        rank = i // 4
        part = ('views', 'configure', 'issue', 'wait')[i % 4]
        lo, hi = (offset + int(seg[k]) for k in ('begin','end'))
        need(lo == end and lo <= hi <= len(source) and seg['rank'] == str(rank)
             and seg['part'] == part, 'non-contiguous native task')
        parts.setdefault(rank, []).append(source[lo:hi])
        end = hi
    return source[:start], parts, source[end:]


def _serial(case, s, ordered, data, facts, pos):
    from .rv_order_text_check import _observations
    fn = facts['function']
    origin = ordered['S_order']['native']
    pre, blocks, tail = _packets(origin['source'], origin['events'], fn)
    old_order = [g[0] for g in case['groups']]
    size = len(old_order)
    need(len(blocks) == size and sorted(old_order) == list(range(size)), 'source coverage')
    by_source = {source: blocks[i] for i, source in enumerate(old_order)}
    observed = data['native']
    text = observed['source']
    need(set(observed) == {'events','source'} and text.startswith(pre), 'changed prologue')
    start = text.index('void '+fn+'(')
    offset = len(pre)
    route = ''
    segments, rows, events, leases = [], [], [], []
    generations = Counter()
    for i, op in enumerate(case['issued']):
        need(len(by_source[i]) == 4, 'incomplete block')
        marker = 3*i+2
        fields = {}
        op['generation'] = i
        for key, payload in op['fields'].items():
            generations[key] += 1
            fields[key] = [i, generations[key], marker-2, payload, marker-1]
        for part, packet in zip(('views','configure','issue','wait'), by_source[i][:3] + [
                '  __tilelang_shadow_wait('+str(marker)+', 0xdeadbeef, 0);\n']):
            need(text.startswith(packet, offset), 'source packet mismatch '+str(i)+' '+part)
            segments.append((i, part, offset-start, offset-start+len(packet)))
            offset += len(packet)
        issued = list(range(i+1))
        events.extend([['configure',i], ['issue',i], ['wait',marker,issued]])
        leases.append(dict(until=marker, fields=fields))
        route += ''.join(str(pos[a['owner']])+',' for a in facts['operations'][i]['accesses']
                         if a['space'] == 'LMEM')+';'
        rows.append(dict(rank=str(i), source=str(i), step='single',
                         tr='9' if op['kind']=='load' else '0', wait=str(marker),
                         span=data['events'][marker-1]['span'], prefix=','.join(map(str, issued))))
    need(text[offset:] == tail, 'wrapper or exit mismatch')
    need(wire_equal(data['instructions'], rows) and wire_equal(data['header'],
         dict(route=route, pool=data['events'][0]['pool'], version=VERSION, variant='S_layout')),
         'route or native instructions')
    _observations(observed['events'], s['schedule_analysis']['emission_events'], segments,
                  case, list(range(size)), fn)
    case.update(groups=[[i] for i in range(size)], prefixes=[list(range(i+1)) for i in range(size)])
    return dict(events=events, leases=leases, inversions=[[a,b] for i,a in enumerate(old_order)
                for b in old_order[i+1:] if a>b], original=digest(origin['source']), text=digest(text))


def evidence(spec, anchor, ordered, cfg, data):
    """Caller has already independently checked the role and S_order sources."""
    from .rv_order_text_check import inspect
    from .rv_order_values import values
    from .rv_mixed_completion import gated
    from .rv_execution_check import reference
    from .rv_mixed_check import reject_permissions
    reject_permissions(data)
    need(set(data) == {'plan','events','header','instructions','before','after','native'}
         and cfg['layout_study'] == VERSION and anchor['replays'] < 4, 'layout request')
    s = anchor['trial']['shadow']
    facts, problem, pos, binding, check = _allocation(spec, s, data)
    order = ordered['S_order']
    case, _ = inspect(s, anchor['trial']['staged']['case'], order['header'],
                      order['instructions'], order['native'])
    packets = _serial(case, s, ordered, data, facts, pos)
    flow = values(dict(s, allocated_facts=facts, native_problem=problem, actual_addresses=pos), case)
    end = cfg['execution_study']['max_end']
    need(end is None or flow['highest_end'] <= end, 'tail cap')
    stage = gated(case, [], 'read')
    if stage['status'] == 'BOUNDED':
        raise TimeoutError('serial phase budget')
    need(stage['status']=='VALID_UNDER_CONTRACT' and stage['exhaustive'] and stage['terminals']
         and stage['distinct_outputs']==1, 'incomplete serial safety proof')
    other = reference(case, [], 'read', stage['witnesses'])
    need(wire_equal(other,{k:stage[k] for k in other}), 'independent phase enumeration')
    return dict(packets=packets, flow=flow, binding=binding, addresses=pos, check=check,
                problem=problem, stage=stage, allocated=digest(data['after']),
                prior=digest(data['before']), total_replays=anchor['replays']+1)


def audit(spec, anchor, ordered, cfg, result):
    material = result['material']
    facts = evidence(spec, anchor, ordered, cfg, material)
    need(wire_equal(result, dict(CLOSED, version=VERSION, status='OBSERVED', material=material,
         evidence=facts, binding=digest([spec,anchor,ordered,cfg,material,facts]))), 'layout receipt')
