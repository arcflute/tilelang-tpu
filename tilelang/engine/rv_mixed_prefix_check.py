# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Audit the all-prior projection directly from assigned nodes and protected C."""
from .rv_contracts import digest
from .rv_mapping_types import wire_equal
from .rv_native_facts import need

VERSION = 'rv-mixed-prefix-v1'
# Separate questions, never an implication from a matching counter.
REQUIRES = {
    'issue_return': 'normal_call',
    'encoded_copy': 'preserved_command',
    'stored': 'checked_non_aliasing_storer',
    'accepted': 'same_target_ordered_delivery',
    'publication': 'same_epoch_complete_producer_prefix',
    'last_read': 'all_input_reads',
    'source_release': 'no_late_consumers',
    'target_reuse': 'no_outstanding_destination_access',
    'device_visible': 'same_domain_visibility',
    'configuration_return': 'last_use_of_each_generation',
    'credit_return': 'per_class_and_total',
    'host_visible': 'separate_host_handoff',
}
UNKNOWN = ('module','worker','core','tls','F','lifetime','epoch','producers',
           'selector','instruction_bit','active','history_floor','threshold',
           'issue_temporary','synchronization_copy','current_pair','mode_pair',
           'mode_origin','mode_generation','registered_destination','command_copy')


def symbols(marker):
    # Even equal values at different cuts do not establish continuity.
    names = list(UNKNOWN) + [side+'.'+key for side in ('arithmetic','dma')
                             for key in ('object','port','lifetime','submitted','completed')]
    return {k:'?cut/%d/%s' % (marker,k) for k in names}


def envelope(entity, export):
    return dict(version=VERSION, binding=digest([VERSION,entity,export]),
                counters=['logical_arithmetic','logical_dma'], structural_match=True,
                conditional='synthetic_test', required=dict(REQUIRES),
                first_loss='no_bound_wait_or_entry_state',
                synthetic_basis='strong_all_prior_and_complete_command_assumptions',
                real='UNKNOWN', SDK_wait_binding='UNBOUND', execution_allowed=False,
                wrapper=dict(original_calls=1, exit='UNKNOWN', host='UNKNOWN'),
                invalidators=['subject_change','epoch_change','unknown_writers',
                              'overwritten_snapshot','incomplete_delivery','weak_wait'])


def check(real,spec,entity,cfg,export,observed):
    """Called at the sealed export boundary and after full root replay."""
    from .rv_mixed_completion import decode
    from .rv_mixed_check import reject_permissions
    from .rv_physical_leases import check as leases
    try:
        reject_permissions([entity,export,observed])
        s = entity['shadow']
        need(export['request']==digest(cfg['execution_study']), 'prefix request mismatch')
        need(entity['status']=='OBSERVED' and s['kind']=='RV_MIXED_SHADOW_TEXT_UNBOUND_V2'
             and export['execution_allowed'] is False and export['entity']==digest(entity)
             and export['protected_text']==s['schedule_source']
             and export['allocated_ir']==s['schedule_after_address']
             and wire_equal(export['positions'],s['actual_addresses'])
             and export['plan']==digest(spec['plan'])==entity['plan_digest'], 'foreign prefix')
        case = decode(real,spec,s,cfg)
        stage = entity['staged']
        need(wire_equal(case,stage['case']) and case['profile']=='P0'
             and stage['status']=='VALID_UNDER_CONTRACT' and stage['weak'] is None
             and stage['domain']=='synthetic_test' and stage['real']=='UNKNOWN'
             and stage['execution_allowed'] is False and stage['credit_at_publish'] is False
             and wire_equal(stage['terminals'],1) and wire_equal(stage['cut_sizes'],[1]*len(case['groups']))
             and leases(real,spec,s,cfg,s['source_identity'],entity['physical'])['status']=='MATCHED',
             'strong V2 source required')
        need(wire_equal(envelope(entity,export),
             {k:v for k,v in observed.items() if k not in ('commands','cuts')}), 'scope')
        verify_rows(case,s,observed['commands'],observed['cuts'])
        return 'MATCHED'
    except (ValueError,TypeError,LookupError,AttributeError,RecursionError):
        return 'INVALID'


def verify_rows(case,s,commands,cuts):
    """Match every read to the latest writer, then discharge outstanding leases."""
    need(type(commands) is list and type(cuts) is list and
         len(commands)==len(case['issued']) and len(cuts)==len(case['groups']), 'coverage')
    ordered = [i for g in case['groups'] for i in g]
    events = s['rebound_plan']['events']
    names, accesses, reg, prior, previous_credit = [], {}, {}, {}, {}
    expected = []
    for rank,i in enumerate(ordered):
        op = case['issued'][i]
        g = next(j for j,v in enumerate(case['groups']) if i in v)
        config = 2*rank+g
        issue = config+1
        marker = 2*len(case['prefixes'][g])+g
        side = int(op['kind']!='add')
        slots = []
        for operand in op['descriptors']:
            lo = operand['native_address']
            if operand['space']=='LMEM':
                owner, = [j for j,v in enumerate(s['actual_addresses']) if v==lo]
                slots.append([operand['index'],owner,lo,lo+s['native_problem']['buffers'][owner]['size']])
        row = dict(source=i,task=op['name'],ordinal=rank,configure=config,issue=issue,
                   marker=marker,side=side,kind=op['kind'],bindings=op['bindings'],slots=slots,
                   reads=op['reads'],target=op['dest'],configuration=[],credit_before=None,
                   target_reuse_before=None,source_release_before=[None]*len(op['reads']),
                   visible_before=[])
        if side in previous_credit:
            previous_credit[side]['credit_before'] = issue
        previous_credit[side] = row
        for name in op['fields']:
            sequence = reg.setdefault(name,[])
            if sequence:
                sequence[-1][1] = config
            sequence.append([[name,len(sequence)+1],None])
            row['configuration'].append(sequence[-1])
        for j,key in enumerate(op['reads']):
            if key.startswith('L'):
                need(key in prior and prior[key]['marker']<config, 'read before drain')
                prior[key]['visible_before'].append([i,j,issue])
            accesses.setdefault(key,[]).append((row,j))
        key = op['dest']
        for reader,j in accesses.pop(key,[]):
            need(reader['marker']<config,'undrained reader')
            reader['source_release_before'][j] = issue
        if key in prior:
            need(prior[key]['marker']<config,'undrained destination')
            prior[key]['target_reuse_before'] = issue
        prior[key] = row
        expected.append(row)
        names.append(op['name'])
    need(wire_equal(commands,expected), 'command lease or consumer')
    total = [0,0]
    for g,group in enumerate(case['groups']):
        prefix = case['prefixes'][g]
        event = 2*len(prefix)+g
        wait = events[event]
        need(wait['kind']=='wait' and wait['coverage_model']=='all_prior_tasks'
             and sorted(wait['covers'])==sorted(names[:len(prefix)]), 'prefix substitution')
        dma = sum(case['issued'][i]['kind']!='add' for i in prefix)
        now = [len(prefix)-dma,dma]
        uses = [[x['source'],*arg] for x in expected[:len(prefix)]
                for arg in x['visible_before'] if arg[0] not in prefix]
        need(wire_equal(cuts[g],dict(marker=event,prior_conditional=prefix[:-len(group)],
             prefix=prefix,pending=group,increment=[x-y for x,y in zip(now,total)],total=now,
             depends_on_arithmetic=now[0]>0,unknowns=symbols(event),outstanding_uses=uses)), 'cut')
        total = now
    need(len(events)==2*len(commands)+len(cuts), 'terminal marker')
