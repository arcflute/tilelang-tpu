# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Saved-input regression helper for compiler-only integration and replay."""
from copy import deepcopy
import json


def probe_addresses(analysis, ordinary, check, events):
    m = analysis['mixed_preview']
    row = next(a for a in [m['control']]+m['attempts'] if a['plan_digest']==m['selected'])
    original = row['shadow']
    digest = check.digest
    spec = dict(program=m['program'], contract=m['contract'], context=m['context'],
                placement={'budget':m['options']['placement_budget']},
                plan=next(r['plan'] for r in m['candidates'] if r['plan_digest']==m['selected']),
                requirements=row['requirements'])
    results = {}
    for mutation in ('control','unordered_map','rehash_overlap','double_geometry',
                     'stale_status','permission','duplicate_key','orphan','reference',
                     'type','missing','extra','storage_address','lifetime','unknown_flag'):
        sh = deepcopy(original)
        before = mutation == 'storage_address'
        r = sh['storage_reference'] if before else sh
        key = 'shadow_after_address' if before else 'schedule_after_address'
        data = json.loads(r[key])
        nodes = data['nodes']

        def ref(node, field):
            return nodes[int(node['attrs'][field])]

        func = nodes[ref(nodes[data['root']],'functions')['data'][1]]
        table = ref(ref(func,'attrs'),'__dict__')
        row2 = r['native_problem']['buffers'][2]
        prefix = 'tilelang.tpu.lmem.'
        keys, values = table['keys'], table['data']
        idx = keys.index(prefix+'address.'+row2['name'])
        imm = nodes[values[idx]]
        if mutation in ('rehash_overlap','storage_address'):
            imm['attrs']['value'] = str(r['actual_addresses'][0])
        elif mutation == 'unordered_map':
            keys.reverse()
            values.reverse()
        elif mutation == 'double_geometry':
            for prob in (r['native_problem'], r['address_check']['actual_problem']):
                prob.update(capacity=524288,bank_count=32)
        elif mutation == 'duplicate_key':
            keys.append(keys[idx])
            values.append(values[idx])
        elif mutation == 'orphan':
            nodes.append(deepcopy(imm))
        elif mutation == 'reference':
            values[idx]=len(nodes)
        elif mutation == 'type':
            imm['attrs']['dtype']='float32'
        elif mutation == 'missing':
            keys.pop(idx)
            values.pop(idx)
        elif mutation == 'extra':
            keys.append(prefix+'address.unknown')
            values.append(values[idx])
        elif mutation == 'lifetime':
            j = keys.index(prefix+'problem.buffer.2.end')
            nodes[values[j]]['attrs']['value']='999'
        elif mutation == 'permission':
            sh['storage_reference']['address_check']['board_allowed']=True
        elif mutation == 'unknown_flag':
            sh['execution_allowed']=0
        elif mutation == 'stale_status':
            r['address_check']['status']='INVALID'
        if mutation not in ('control','permission','unknown_flag','stale_status'):
            r[key]=json.dumps(data)
            facts = r['allocated_facts']
            facts['IR_digest']=digest(r[key])
            owners=sh['storage_reference']['storage_check']['slot_to_owner']
            native={k:v for k,v in facts.items() if k!='source_tasks'}
            new=check.check_addresses(r['native_problem'],r['actual_addresses'],native,owners,
                                      sh['allocation_limits'])
            r['address_check'].update(new,actual_IR=facts['IR_digest'])
            if not before:
                r['allocated_event_binding']['IR_digest']=facts['IR_digest']
                r['allocated_IR_check']=events.check_relation(r['reference_facts'],facts,m['program'],
                    r['rebound_plan'],m['contract'],m['context'],r['allocated_event_binding'])
        result=check.check_result(analysis,spec,sh,ordinary,m['source_identity'])
        results[mutation]=dict(result=result,mutation=digest(sh))
        assert result['status']==(check.VALID if mutation in ('control','unordered_map')
                                  else 'INVALID'), (mutation,result)
    ref=deepcopy(original['storage_reference'])
    ref['reservation_addresses'][-1]=ref['native_problem']['capacity']
    ref['reservation_check']=check.check_addresses(ref['native_problem'],ref['reservation_addresses'],
        ref['shadow_facts'],ref['storage_check']['slot_to_owner'],original['allocation_limits'])
    assert 'native_capacity' in ref['reservation_check']['violations']
    assert not check.placement_conflict(analysis,spec,ref,m['source_identity'])
    # Isolate the deterministic replay check from the rejection status gate.
    try:
        check._placements(ref,ref['shadow_facts'],ref['storage_check']['slot_to_owner'],
                          original['allocation_limits'])
    except ValueError as exc:
        assert 'forged separate reservation' in str(exc)
        results['false_retry']=str(exc)
    else:
        raise AssertionError('fabricated capacity conflict accepted')
    return results
