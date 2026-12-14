# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Consume only independently checked controls, choices and assigned modules."""
from .rv_contracts import digest
from .rv_mapping_types import wire_equal
from .rv_native_facts import need

VERSION = 'rv-load-reference-v1'


def identity(program, serial, entity, ordinary, export, prefix, native):
    return digest([VERSION, program, serial, entity, ordinary, export, prefix, native])


def physical_row(receipt, source):
    """Decode an issue in its own allocation. Input order is not issue order."""
    shadow = receipt['shadow']
    case = receipt['staged']['case']
    op = case['issued'][source]
    order = [i for group in case['groups'] for i in group]
    rank = order.index(source)
    accesses = shadow['allocated_facts']['operations'][rank]['accesses']
    write, = [a for a in accesses if a['mode']==2 and a['space']=='LMEM']
    j = write['owner']
    addr = shadow['actual_addresses'][j]
    events = shadow['C_check']['recovered_events']
    issue, = [n for n, e in enumerate(events) if e['kind']=='issue' and e['task']==op['name']]
    marker = next(n for n in range(issue+1, len(events)) if events[n]['kind']=='wait')
    counts = {key:sum(key in case['issued'][i]['fields'] for i in order[:rank+1])
              for key in op['fields']}
    obs = shadow['C_check']['observation']
    call = obs['instances'][obs['issue_order'][rank]]['call']
    return dict(owner=j, address=addr, end=addr+shadow['native_problem']['buffers'][j]['size'],
                rank=rank, configure=issue-1, issue=issue, wait=marker, generations=counts,
                assignment=digest(shadow['schedule_after_address']), bindings=op['bindings'],
                descriptors=op['descriptors'], accesses=accesses, call=call)


def audit(real, spec, serial_spec, serial, entity, cfg, ordinary, export, prefix, native, view):
    """Root replay must also validate the pool, choice, prefix and any V3 text."""
    from .rv_mixed_completion import decode
    from .rv_c_observation import inspect_c
    try:
        obs = inspect_c(real['lifecycle'], dict(source=ordinary, events=real['emission_events'],
                                               format='rv-copy-add-C-v1'))
        need(not obs['violations'] and not obs['body_waits'] and
             obs['structure']=='MATCHED_SUPPORTED_C_STRUCTURE', 'ordinary C')
        p = spec['program']
        need(cfg['load_reference']==VERSION and export['request']==digest(cfg['execution_study'])
             and export['entity']==digest(entity) and export['plan']==digest(spec['plan']),
             'changed request')
        cases = []
        for r, q in ((serial, serial_spec), (entity, spec)):
            case = decode(real, q, r['shadow'], cfg)
            stage = r['staged']
            need(r['status']=='OBSERVED' and stage['status']=='VALID_UNDER_CONTRACT'
                 and stage['weak'] is None and wire_equal(case, stage['case'])
                 and wire_equal(q['program'], p) and case['profile']=='P0', 'unbound case')
            cases.append(case)
        start, actual = cases
        src = start['source']
        need(start['groups']==[[i] for i in range(len(src))] and
             wire_equal(src, actual['source']), 'serial order')
        # Independently resolve every source read in program order. A local
        # address reused in another iteration is not a definition identity.
        defs, uses, values = {}, {}, []
        arithmetic = []
        for i, op in enumerate(src):
            args = []
            for k, name in enumerate(op['reads']):
                if name.startswith('G'):
                    args.append(name)
                else:
                    v = defs[name]
                    uses.setdefault(v, []).append([i,k])
                    args.append(values[v])
            if op['kind']=='add':
                arithmetic.append((i, [defs[key] for key in op['reads']]))
                expr = ['fp16_add', i, *args, 'round=0', 'satu=0,false']
            else:
                expr = ['copy', i, *args]
            values.append(digest(expr))
            defs[op['dest']] = i
        node, pair = arithmetic[0]
        need(len(pair)==len(set(pair))==2 and all(src[i]['kind']=='load' for i in pair)
             and start['groups'][:2]==actual['groups'][:2]==[[i] for i in pair]
             and start['groups'][2]==[node], 'not a comparable entry')
        orders = [[i for group in case['groups'] for i in group] for case in cases]
        expected = []
        for i in pair+[node]:
            task = p['tasks'][i]
            fields = {key:task[key] for key in ('origin','iteration','operation')}
            row = dict(fields, source=i, task=task['name'], span=task['source']['span'],
                       operands=task['source']['operand_origins'], value=values[i],
                       ordinary=[a['native'] for a in task['accesses']], consumers=uses.get(i,[]))
            for key, receipt, order in zip(('serial','selected'), (serial,entity), orders):
                record = physical_row(receipt, i)
                issue = receipt['staged']['case']['issued'][i]
                need(record['rank']==order.index(i) and issue['name']==task['name']
                     and issue['dest']=='L'+str(record['address'])
                     and record['bindings']==start['issued'][i]['bindings'], 'physical role')
                if key=='selected':
                    cmd = prefix['commands'][record['rank']]
                    need(cmd['source']==i and record['issue']==cmd['issue']
                         and record['wait']==cmd['marker'] and
                         dict(pair[0] for pair in cmd['configuration'])==record['generations'],
                         'prefix event')
                row[key] = record
            expected.append(row)
        result = dict(version=VERSION, domain='synthetic_test', execution_allowed=False,
                      binding=identity(p,serial,entity,ordinary,export,prefix,native),
                      roles=expected, matching_addresses=[
                          v['serial']['address']==v['selected']['address'] for v in expected],
                      after_second=orders[1][2], serial_next=node,
                      waits=[row['selected']['wait'] for row in expected[:2]],
                      ordinary=digest(ordinary), ordinary_body_waits=0, shadow_waits='position_only',
                      real='UNKNOWN', history='not_supplied', SDK_wait_binding='UNBOUND',
                      queue_instances='UNKNOWN')
        return 'MATCHED' if wire_equal(result,view) else 'INVALID'
    except (ValueError,TypeError,LookupError,AttributeError,RecursionError,StopIteration):
        return 'INVALID'
