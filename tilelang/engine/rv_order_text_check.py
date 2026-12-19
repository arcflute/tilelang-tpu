# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Reconstruct each native segment using the audited V2 and assigned IR.

The grammar is deliberately narrow. No normalization, editing of a protected
text, or replay through a code generator is involved.
"""
from collections import Counter
from copy import deepcopy
import re

from .rv_contracts import digest
from .rv_mapping_types import wire_equal
from .rv_native_facts import read_assignment, need
from .rv_order_check import VERSION, CLOSED, DESCRIPTOR_VERSION
from .rv_shadow_schedule_check import MIXED_GUARD


def _groups(case, variant):
    need(variant in ('G_pre','S_order','S_desc') and case['profile']=='P0', 'unsupported comparison')
    grouped = variant=='G_pre'
    out = []
    for group in case['groups']:
        if grouped and len(group)==2:
            out.append(group)
            grouped = False
        else:
            out.extend([i] for i in group)
    need(not grouped, 'no independent original pair')
    return out


def _register(op, paired):
    if op['kind']!='load':
        return '0'
    return op['descriptors'][1]['descriptor_args'][0] if paired else '9'


def _check_load(op, reg, old, new):
    # All fields except the local descriptor number have to be identical.
    need(len(old)==len(new)==2 and old[0]==new[0], 'load configuration')
    pattern = r'  rvt_tr\((\d+), (.*)\);\n'
    a, b = (re.fullmatch(pattern,v[1]) for v in (old,new))
    dest = op['descriptors'][1]
    need(a and b and a[1]==dest['descriptor_args'][0] and b[1]==reg and a[2]==b[2],
         'wrong load descriptor')
    payload = op['fields'].pop(dest['register'])
    payload[0] = reg
    dest.update(register='TR'+reg,descriptor_args=payload[:])
    op['fields'][dest['register']] = payload


def inspect(shadow, original, header, rows, native):
    """Read every line against the verified, same-entity configuration payload."""
    return _inspect(shadow, original, header, rows, native)


def _inspect(shadow, original, header, rows, native, *, test_guard=None, subset=None, direction=None):
    """The test consumer also checks a concrete call at every required boundary."""
    guard = MIXED_GUARD if test_guard is None else test_guard
    late = subset is not None or (test_guard is not None and header['variant'] == 'G_late')

    from .rv_descriptor_check import spare
    case = deepcopy(original)
    emitted = shadow['schedule_analysis']['emission_events']
    blocks = [r['emitted_c'] for r in emitted if r['kind']=='operation']
    base = shadow['schedule_source']
    text = native['source']
    need(set(native)=={'source','events'} and text.startswith(guard)
         and base.startswith(MIXED_GUARD) and text.isascii(), 'guarded ASCII required')
    order = [i for group in case['groups'] for i in group]
    reverse = scoped = False
    if direction is not None:
        need(test_guard is not None and subset is None and not late, 'direction guard')
        reverse, scoped = direction
        need(type(reverse) is type(scoped) is bool and (reverse or scoped), 'direction flags')
        label = 'G_pre' + ('_rev' if reverse else '') + ('_par' if scoped else '')
        need(header['variant']==label, 'direction label')
        groups = _groups(case, 'G_pre')
    elif subset is None:
        groups = _groups(case, 'G_pre' if late else header['variant'])
    else:
        # Split only along a validated original two-command boundary.
        need(case['profile'] == 'P0' and test_guard is None and
             re.fullmatch('[01]{1,4}', subset), 'protected P0 subset')
        pairs = [g for g in original['groups'] if len(g) == 2]
        need(len(pairs) == len(subset), 'pair count')
        joined = [g for bit,g in zip(subset,pairs) if bit == '1']
        groups = [part for g in original['groups']
                  for part in ([g] if g in joined else [[v] for v in g])]
    retained = None
    version = VERSION if direction is None else "rv-pair-direction-v1"
    if header['variant'] == 'S_desc':
        version = DESCRIPTOR_VERSION
        # Use the physical instructions and the old drain boundaries, not a proposed row.
        reg = spare(case['descriptor_pool'])
        need(type(reg) is int, 'unavailable local descriptor')
        first = next((g for g in original['groups'] if len(g) > 1), None)
        need(first and len(first) == 2, 'missing original pair')
        load, add = (original['issued'][i] for i in first)
        need(load['kind'] == 'load' and add['kind'] == 'add'
             and _register(load, True) == str(reg)
             and not set(load['fields']).intersection(add['fields'])
             and load['dest'] not in add['reads'] + [add['dest']], 'wrong physical pair')
        retained = first[0]
    conf = [e for e in shadow['native_descriptor'] if e['kind']=='configure']
    facts = shadow['allocated_facts']
    problem, pos = read_assignment(shadow['schedule_after_address'],facts,
                                   [e['span'] for e in conf])
    need(wire_equal(problem,shadow['native_problem']) and wire_equal(pos,shadow['actual_addresses'])
         and case['shape']==[4,32] and len(order)==len(rows)==len(conf)==len(blocks)
         and len(order)<=32, 'assignment shape')
    route = ''.join(''.join(str(pos[a['owner']])+',' for a in op['accesses']
                            if a['space']=='LMEM')+';' for op in facts['operations'])
    expected = dict(variant=header['variant'], version=version, route=route, pool=conf[0]['pool'])
    if subset is not None:
        count = len(joined)
        expected.update(version='rv-pair-subset-v1', variant='late_subset', mask=subset,
                        uses=str(count), lifetime=('per_group' if count > 1 else
                                                   'once' if count else 'none'),
                        credits='2' if count else '1')
    need(wire_equal(header,expected), 'assignment routing')
    fn = facts['function']
    start = text.index('void '+fn+'(')
    first = base.index(blocks[0])
    offset = len(guard) + first - len(MIXED_GUARD)
    need(text[len(guard):offset] == base[len(MIXED_GUARD):first], 'ABI or stride initialization')
    oldpos = first
    templates = []
    for block in blocks:
        need(base.startswith(block,oldpos), 'V2 operation boundary')
        oldpos += len(block)
        marker = re.match(r'  __tilelang_shadow_wait\(\d+\);\n',base[oldpos:])
        if marker:
            oldpos += marker.end()
        lines = block.splitlines(True)
        j = next(k for k,line in enumerate(lines) if line.startswith('  rvt_'))
        templates.append((lines[:j],lines[j:-1],lines[-1]))
    observations, events, prefixes, leases = [], [], [], []
    seq, generations = [], Counter()
    expected_rows = []

    def segment(k,part,count):
        nonlocal offset
        lines = []
        lo = offset
        for _ in range(count):
            end = text.index('\n',offset)+1
            lines.append(text[offset:end])
            offset = end
        observations.append((k,part,lo-start,offset-start))
        return lines

    for group in groups:
        ids = [len(seq)+n for n in range(len(group))]
        pair = len(ids)==2
        ops = [case['issued'][i] for i in group]
        if pair:
            a,b = ops
            need(a['kind']=='load' and b['kind']=='add' and
                 a['dest'] not in b['reads']+[b['dest']] and b['dest'] not in a['reads']
                 and not set(a['fields']).intersection(b['fields'])
                 and _register(a,True)==str(spare(case['descriptor_pool'])), 'alias or TR conflict')
        held = {}
        # Shared drain and leases. Late setup consumes each operation
        # immediately. Preconfiguration prepares both before either issue.
        batches = [([k], [op]) for k, op in zip(ids, ops)] if late else [(ids, ops)]
        for batch, actions in batches:
            for k in batch:
                views = templates[k][0]
                need(segment(k,'views',len(views))==views, 'tensor view order')
            for k,op in zip(batch, actions):
                config = templates[k][1]
                actual = segment(k,'configure',len(config))
                if op['kind']=='load':
                    _check_load(op,_register(op,pair or order[k] == retained),config,actual)
                else:
                    need(actual==config,'changed descriptor or numeric mode')
                for key,payload in op['fields'].items():
                    need(key not in held,'unreleased configuration')
                    generations[key] += 1
                    held[key] = [order[k],generations[key],len(events),payload]
                events.append(['configure',order[k]])
            if pair and scoped:
                need(segment(ids[-1], 'parallel_open', 1)==['  rvt_parallel(1);\n'], 'scope entry')
                events.append(['parallel_open', len(events)])
            issues = list(zip(batch,actions))
            if pair and reverse:
                issues.reverse()
            for k,op in issues:
                line, = segment(k,'issue',1)
                reg = _register(op,pair or order[k] == retained)
                if op['kind']=='load':
                    need(line=='  rvt_dma_ld('+reg+', 32);\n','load issue')
                else:
                    need(line==templates[k][2], 'instruction mismatch')
                i = order[k]
                seq.append(i)
                events.append(['issue',i])
                for key in op['fields']:
                    held[key].append(len(events)-1)
                if direction is not None:
                    continue
                last = k==ids[-1]
                expected_rows.append(dict(rank=str(k),source=str(i),span=conf[k]['span'],
                    tr=reg,step=('rename' if i == retained else 'single' if not pair else 'join' if last else 'late' if late else 'prepare'),
                    wait=str(len(events)) if last else '-',
                    prefix=','.join(map(str,seq)) if last else ''))
                if subset is not None:
                    gen = generations['TR'+str(spare(case['descriptor_pool']))] if pair else 0
                    expected_rows[-1]['generation'] = str(gen)
        if pair and scoped:
            need(segment(ids[-1], 'parallel_close', 1)==['  rvt_parallel(0);\n'], 'scope exit')
            events.append(['parallel_close', len(events)])
        if direction is not None:
            for k, op in zip(ids, ops):
                last = k == ids[-1]
                expected_rows.append(dict(rank=str(k), issue_rank=str(seq.index(order[k])),
                    source=str(order[k]),span=conf[k]['span'],tr=_register(op,pair),
                    step='single' if not pair else 'join' if last else 'prepare',
                    wait=str(len(events)) if last else '-',
                    prefix=','.join(map(str,seq)) if last else ''))
        marker = len(events)
        wait = ('  __tilelang_shadow_wait('+str(marker)+', 0xdeadbeef, 0);\n'
                if test_guard is None else '  rvt_sync_i(0xdeadbeef, 0);\n')
        need(segment(ids[-1], 'wait', 1) == [wait], 'completion request')
        leases.append(dict(until=marker,fields=held))
        prefixes.append(seq[:])
        events.append(['wait',marker,seq[:]])
    need(wire_equal(rows,expected_rows) and text[offset:]==base[oldpos:]
         and len(events)<=128 and text.count('rvt_sync_i(') == (1 if test_guard is None else len(groups)+1), 'instruction, drain or wrapper')
    _observations(native['events'],emitted,observations,case,order,fn)
    if reverse:
        groups = [g[::-1] for g in groups]
    case.update(groups=groups,prefixes=prefixes)
    if header['variant'] in ('S_order', 'S_desc') or (subset is not None and not joined):
        case['credits'] = 1
    from .rv_order_values import values
    flow = values(shadow,case,allocation_order=order if direction is not None else None)
    return case,dict(events=events,leases=leases,flow=flow,groups=groups,
                     waits=len(groups),wrapper=1,peak=max(map(len,groups)),
                     physical=digest([shadow['schedule_after_address'],rows,events,text]))


def _observations(log, v2, spans, case, order, fn):
    first = next(i for i,v in enumerate(v2) if v['kind']=='descriptor')
    last = max(i for i,v in enumerate(v2) if v['kind']=='shadow_wait')
    expected = v2[:first]
    for k,part,begin,end in spans:
        task = fn+'/t'+str(k)
        if part=='configure':
            op = case['issued'][order[k]]
            operands = op['descriptors']
            for j in ([1,2,0] if op['kind']=='add' else [0,1]):
                d = operands[j]
                expected.append(dict(function=fn, task_id=task, kind='descriptor',
                    register=d['register'], tensor=d['tensor'], layout=d['layout'],
                    capture='UNKNOWN', access='configure_and_use'))
        entry = dict(function=fn,task_id=task,kind='order_segment',rank=str(k),part=part,
                     begin=str(begin),end=str(end))
        expected.append(entry)
    need(wire_equal(expected + v2[last+1:], log),
         'native segment attribution')


def verify(real,spec,cfg,anchor,label,root,v):
    from .rv_mixed_completion import decode, gated, serial_descriptor
    from .rv_execution_check import reference
    r = anchor['trial']
    shadow = r['shadow']
    need(v['header']['variant']==label and anchor['control']=='NOT_REQUESTED'
         and r['staged']['status']=='VALID_UNDER_CONTRACT', 'variant scope')
    old = decode(real,spec,shadow,cfg)
    case,ledger = inspect(shadow,old,v['header'],v['instructions'],v['native'])
    prepared = label=='G_pre'
    pairs = [g for g in case['groups'] if len(g)==2]
    checks = [('free',[],'read')]
    if prepared:
        checks.extend([('before_reads',pairs,'read'),('publish_only',pairs,'publish')])
    results = {}
    for name,edges,gate in checks:
        stage = (serial_descriptor(case, old) if label == 'S_desc' else
                 gated(case,edges,gate,prepare=prepared))
        need(stage['status']=='VALID_UNDER_CONTRACT' and stage['exhaustive'] and stage['terminals']
             and stage['distinct_outputs']==1 and stage['atomic']['status']=='ATOMIC_FULL_DRAIN_ONLY',
             'incomplete safety proof')
        other = reference(case,edges,gate,stage['witnesses'],prepare=prepared)
        need(wire_equal(other,{k:stage[k] for k in other}), 'phase enumeration')
        results[name] = stage
    want = dict(CLOSED,header=v['header'],instructions=v['instructions'],native=v['native'],
                ledger=ledger,runs=results,
                binding=digest([root,v['header'],v['instructions'],v['native'],ledger,results]))
    need(wire_equal(want,v),'stale ordered receipt')
