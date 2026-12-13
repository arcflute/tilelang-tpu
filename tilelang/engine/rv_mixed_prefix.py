# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Forward conditional cuts and backward uses for one sealed mixed V2 receipt."""
from copy import deepcopy

from .rv_contracts import digest
from .rv_mixed_prefix_check import envelope, symbols


def describe(entity, export):
    """Work backwards from concrete reads, kills and register definitions.

    A logical count is never used as a hardware target. Keep a publication
    question even for writes which have no consumer.
    """
    case = entity['staged']['case']
    samples = entity['sampling']['samples']
    d = entity['physical']['generations']
    shadow = entity['shadow']
    history, next_write, users, commands = {}, {}, {}, []
    for sample in reversed(samples):
        i = sample['source']
        op = case['issued'][i]
        out = op['dest']
        source_kills = [next_write.get(k) for k in op['reads']]
        generations = [x for x in d if x['reader']==sample['issue']]
        allocated = shadow['allocated_facts']['operations'][sample['rank']]
        local = []
        for a in allocated['accesses']:
            if a['space']=='LMEM':
                j = a['owner']
                addr = shadow['actual_addresses'][j]
                length = shadow['native_problem']['buffers'][j]['size']
                local.append([a['operand'],j,addr,addr+length])
        commands.append(dict(source=i, task=op['name'], ordinal=sample['rank'],
            configure=sample['configure'], issue=sample['issue'], marker=sample['marker'],
            side=sample['side'], kind=op['kind'], bindings=op['bindings'], slots=local,
            reads=op['reads'], target=out, source_release_before=source_kills,
            target_reuse_before=next_write.get(out), visible_before=users.pop(out,[])[::-1],
            configuration=[[x['key'],x['next_write']] for x in generations],
            credit_before=history.get(sample['side'])))
        history[sample['side']] = sample['issue']
        next_write[out] = sample['issue']
        for pos,key in reversed(list(enumerate(op['reads']))):
            users.setdefault(key,[]).append([i,pos,sample['issue']])
    commands.reverse()

    cuts, prefix, previous, counts = [], [], [], [0,0]
    for marker in shadow['C_check']['waits']:
        start = len(prefix)
        group = commands[start:marker['after_nodes']]
        inc = [0,0]
        for op in group:
            inc[op['side']] += 1
            counts[op['side']] += 1
            prefix.append(op['source'])
        end = marker['event_id']
        cuts.append(dict(marker=end, prior_conditional=previous, prefix=prefix[:],
            pending=[op['source'] for op in group], increment=inc, total=counts[:],
            depends_on_arithmetic=bool(counts[0]), unknowns=symbols(end),
            outstanding_uses=[[op['source'],*arg] for op in commands[:len(prefix)]
                              for arg in op['visible_before'] if arg[2]>end]))
        previous = prefix[:]
    report = envelope(entity,export)
    report.update(commands=commands,cuts=cuts)
    return deepcopy(report)
