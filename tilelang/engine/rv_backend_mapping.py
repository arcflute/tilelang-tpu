# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Describe an unapplied plan; this module emits no SDK or executable program."""
from copy import deepcopy
import json
from .rv_contracts import digest
from .rv_evidence import admit_evidence, collect_evidence, WAIT_RIGHTS
from .rv_mapping_types import MappingDescription, mapping_rules, fingerprints, plain
from .rv_c_observation import operation_call, config_calls, calls, UnsupportedC


def describe_mapping(program, plan, contract, context, validation, evidence, rules, code=None):
    if not hasattr(validation, 'is_current') or not validation.is_current(program, plan, contract, context):
        raise ValueError('plan validation is stale or absent')
    admission = admit_evidence(program, contract, context, evidence, code)
    tasks = {t['name']: t for t in program['tasks']}
    events, blockers = [], []
    synthetic = rules['domain'] == 'synthetic'
    for index, event in enumerate(plan['events']):
        row = {'plan_index': index, 'kind': event['kind']}
        if event['kind'] in ('issue', 'configure'):
            name = event['task']; t = tasks[name]
            row.update(task=name, origin=t['origin'], iteration=deepcopy(t['iteration']),
                       task_digest=digest(t), states=deepcopy(t['states']), instruction_class=t['resource'])
            fragment = t['source'].get('emitted_c', '')
            if event['kind'] == 'configure':
                row['target'] = rules['configure'] if synthetic else 'observed.configuration'
                row['definitions'] = deepcopy(t['states'])
                row['calls'] = [] if synthetic else config_calls(fragment)
            else:
                row['operation'] = t['operation']
                row['actual_call'] = None
                if synthetic: row['target'] = rules['issue']
                else:
                    try: row['actual_call'] = operation_call(fragment)
                    except UnsupportedC as exc: blockers.append(str(exc))
                    row['target'] = row['actual_call']['name'] if row['actual_call'] else None
                row['operands'] = []
                for i,(a,aid) in enumerate(zip(t['accesses'],plan['bindings'][name])):
                    alloc = plan['allocations'][aid]
                    row['operands'].append({'index':i,'storage':a['storage'],'mode':a['mode'],
                        'region':deepcopy(a['region']),'space':a['space'],'may_alias':a['may_alias'],
                        'allocation':aid,'version':alloc['version'],'native':deepcopy(alloc['native']),
                        'coordinates':'native_per_lane_with_layout' if a['space']=='LMEM' else 'logical_tensor'})
        elif event['kind']=='wait':
            prefix='waits.'+event['rule']+'.'
            row.update(rule=event['rule'], covers=deepcopy(event['covers']), target=rules['wait'],
                       coverage=rules['coverage'], rights={k:admission['grants'].get(prefix+k) for k in WAIT_RIGHTS},
                       instruction_classes=deepcopy(contract['waits'].get(event['rule'],{}).get('classes',[])))
            row['actual_call'] = None
            if not synthetic and code is not None:
                observed = [c for c in calls(code['source']) if c['name']=='rvt_sync_i']
                row['actual_call'] = observed[-1] if len(observed)==1 else None
                blockers.append('observed sync request is not an admitted wait/reuse/host-visibility guarantee')
        elif event['kind']=='release':
            row['allocation']=event['allocation'];row['target']='analysis.release'
        else:
            blockers.append('unsupported mapping event:' + event['kind'])
        events.append(row)
    data={'schema':1,'kind':'NON_EXECUTABLE_MAPPING_DESCRIPTION','executable':False,'execution_authorized':False,
          'inputs':fingerprints(program,plan,contract,context,validation,evidence,rules,code),
          'rule_version':rules['version'],'domain':rules['domain'],'events':events,
          'resources':deepcopy(context.get('resources')),'allocations':deepcopy(plan['allocations']),
          'final_consumers':deepcopy(plan['final_consumers']),
          'evidence_admission':admission,'blockers':blockers,
          'meaning':'diagnostic event description only; no plan applied and no execution permission'}
    return MappingDescription(json.dumps(data,sort_keys=True,allow_nan=False))


def repropose_global(program, contract, context):
    """Explicit synthetic restriction: a NEW contract, plan and verification.

    No in-place coverage rewrite and no reuse of an earlier validation result.
    A real unknown backend must supply reviewed evidence first.
    """
    if contract['kind']!='synthetic' or context.get('domain')!='synthetic_test':
        raise ValueError('global reproposal requires explicit synthetic capability')
    from .rv_async_proposals import propose_async_plans
    new = deepcopy(contract)
    for rule in new['waits'].values(): rule['coverage']='all_prior_tasks'
    out=propose_async_plans(program,new,context)
    return {'source_contract_digest':digest(contract),'planning_contract':new,
            'planning_contract_digest':digest(new),'preview':out,'prior_validation_reused':False}


def preview_safely(analysis, source, source_identity=None):
    """Real compilation diagnostic entry, isolated from code generation."""
    try:
        from .rv_plan_verify import verify_plan
        from .rv_mapping_verify import check_mapping
        p,q,c,ctx=(analysis[k] for k in ('lifecycle','plan','capability_contract','verification_context'))
        code={'source':source,'events':analysis['emission_events'],'format':'rv-copy-add-C-v1',
              'producer':{'observation_api':'target.build.tilelang_tpu_explain',
                          'IR_digests':{k:digest(v) for k,v in analysis.get('stages',{}).items()},
                          'identity':deepcopy(source_identity)}}
        v=verify_plan(p,q,c,ctx)
        evidence=collect_evidence(p,c,ctx,code=code)
        rules=mapping_rules('real')
        mapping=describe_mapping(p,q,c,ctx,v,evidence,rules,code)
        result=check_mapping(p,q,c,ctx,v,evidence,rules,mapping,code).as_dict()
        return {'status':'MAPPING_DIAGNOSTIC','compiler_only':True,'applied_to_IR':False,
                'mapping':mapping.as_dict(),'check':result,'evidence':evidence.as_dict(),
                'rules':rules,'code_observation':code,'original_C_fallback':True}
    except Exception as exc:
        return {'status':'mapping_analysis_failed','compiler_only':True,'applied_to_IR':False,
                'execution_allowed':False,'original_C_fallback':True,
                'diagnostics':[type(exc).__name__+': '+str(exc)]}
