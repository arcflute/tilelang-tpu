# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent mapping checker: original plan + final C + admitted guarantees.

Does not import the mapping generator, use its summary, or repeat its scheduling
decisions. The existing independent plan checker rechecks lifetimes/resources;
this checker separately reconstructs mapped events and compares actual C data.
"""
from copy import deepcopy
import json
from .rv_contracts import digest
from .rv_plan_verify import verify_plan
from .rv_mapping_types import MappingResult, mapping_rules, fingerprints, plain, wire_equal
from .rv_evidence import admit_evidence, WAIT_RIGHTS, value_fields
from .rv_c_observation import inspect_c


def check_mapping(program, plan, contract, context, validation, evidence, rules, mapping, code=None):
    inputs=();mapping_hash=''
    bad,gaps=[],[];structure='UNKNOWN';observation=None;checked=None
    def violation(rule, detail=None): bad.append({'rule':rule,'detail':detail})
    def gap(rule, detail=None): gaps.append({'rule':rule,'detail':detail})
    try:
        inputs=fingerprints(program,plan,contract,context,validation,evidence,rules,code)
        # JSON is the immutable description's wire representation (tuples become
        # arrays). Normalize a copy, never mutate the caller's compiler objects.
        program,plan,contract,context=json.loads(json.dumps(
            [program,plan,contract,context],allow_nan=False))
        m=deepcopy(plain(mapping));mapping_hash=digest(m)
        if (type(m.get('schema')) is not int or m.get('schema')!=1 or m.get('kind')!='NON_EXECUTABLE_MAPPING_DESCRIPTION' or
                m.get('executable') is not False or m.get('execution_authorized') is not False):
            violation('mapping_must_be_non_executable')
        if m.get('inputs')!=list(inputs): violation('mapping_inputs_changed')
        if not hasattr(validation,'is_current') or not validation.is_current(program,plan,contract,context):
            violation('stale_plan_validation')
        if rules != mapping_rules(rules['domain'],rules['coverage']): violation('mapping_rule_identity_changed')
        synthetic=rules['domain']=='synthetic'
        if synthetic != (contract['kind']=='synthetic' and context.get('domain')=='synthetic_test'):
            violation('mapping_domain_mismatch')
        if m.get('rule_version')!=rules['version'] or m.get('domain')!=rules['domain']:
            violation('mapping_rule_identity_changed')
        # A forged cached VALID result cannot override a fresh independent check.
        original=verify_plan(program,plan,contract,context).as_dict()
        if plain(validation).get('status')!=original['status']: violation('forged_validation_status')
        for row in original['violations']: violation('plan:'+row['rule'],row)
        for row in original['obligations']: gap('plan:'+row['rule'],row)
        admission=admit_evidence(program,contract,context,evidence,code)
        for row in admission['violations']: violation('evidence:'+row)
        # Record unknown evidence per field, but do not require physical-resource
        # mapping/cost facts that are irrelevant to a finite event description.
        field_values=value_fields(contract,context)
        for field,f in field_values.items():
            if field in ('facts.physical_resource_mapping','facts.backend_mapping'): continue
            if field not in admission['grants'] and f.get('value') is not None:
                gap('mapping_guarantee_unadmitted',field)
        if not synthetic:
            gap('real_semantic_provider_not_admitted')
            if code is None: gap('actual_C_not_supplied')
            else:
                if not code.get('producer',{}).get('identity'):
                    gap('codegen_provenance_unknown')
                observation=inspect_c(program,code);structure=observation['structure']
                for row in observation['violations']: violation('C:'+row)
                for row in observation['obligations']: gap('C:'+row)
        if not wire_equal(m.get('resources'),context.get('resources')): violation('mapping_resource_context_changed')
        if not wire_equal(m.get('allocations'),plan['allocations']): violation('mapping_allocations_changed')
        if m.get('final_consumers')!=plan['final_consumers']: violation('mapping_final_consumers_changed')
        tasks={t['name']:t for t in program['tasks']}
        mapped=m.get('events')
        if not isinstance(mapped,list) or len(mapped)>1024: raise ValueError('mapping event schema/budget')
        if len(mapped)!=len(plan['events']): violation('mapping_event_missing_or_duplicated')
        rebuilt=deepcopy(plan);rebuilt['events']=[];rebuilt['allocations']=deepcopy(m['allocations'])
        issued=[]; mapped_issue=[]
        for index,event in enumerate(mapped):
            if index>=len(plan['events']): violation('extra_mapping_event',index);continue
            wanted=plan['events'][index]
            if type(event.get('plan_index')) is not int or event.get('plan_index')!=index or event.get('kind')!=wanted['kind']:
                violation('mapping_event_order',index);continue
            kind=event['kind']
            if kind in ('configure','issue'):
                n=event.get('task')
                if n!=wanted.get('task') or n not in tasks:
                    violation('mapping_task_mismatch',index);continue
                t=tasks[n]
                if ('synthetic_destination_TR' in event or n in plan.get('load_tr', {})) and (
                        not synthetic or n not in plan.get('load_tr', {}) or
                        not wire_equal(event.get('synthetic_destination_TR'), plan['load_tr'][n])):
                    violation('mapping_descriptor_identity', n)
                for field,value in [('origin',t['origin']),('iteration',t['iteration']),('task_digest',digest(t)),('states',t['states']),('instruction_class',t['resource'])]:
                    if not wire_equal(event.get(field),value): violation('mapping_'+field+'_mismatch',n)
                if kind=='configure':
                    if not wire_equal(event.get('definitions'),t['states']): violation('configuration_definition_mismatch',n)
                    if synthetic:
                        if event.get('target')!=rules['configure'] or event.get('calls')!=[]: violation('synthetic_configuration_target',n)
                    elif observation and n in observation['instances']:
                        if event.get('target')!='observed.configuration': violation('actual_configuration_target',n)
                        if event.get('calls')!=observation['instances'][n]['configurations']: violation('actual_configuration_call_mismatch',n)
                    rebuilt['events'].append({'kind':'configure','task':n})
                    continue
                issued.append(n);mapped_issue.append(n)
                if event.get('operation')!=t['operation']: violation('mapping_operation_mismatch',n)
                operands=event.get('operands',[])
                if len(operands)!=len(t['accesses']): violation('operand_count',n)
                bindings=[]
                for i,(a,operand) in enumerate(zip(t['accesses'],operands)):
                    aid=plan['bindings'][n][i];allocation=plan['allocations'][aid]
                    expected={'index':i,'storage':a['storage'],'mode':a['mode'],'space':a['space'],
                              'region':a['region'],'may_alias':a['may_alias'],'allocation':aid,'version':allocation['version'],
                              'native':allocation['native'],'coordinates':'native_per_lane_with_layout' if a['space']=='LMEM' else 'logical_tensor'}
                    if not wire_equal(operand,expected): violation('operand_value_version_or_geometry_mismatch',{'task':n,'operand':i})
                    bindings.append(operand.get('allocation'))
                rebuilt['bindings'][n]=bindings
                if synthetic:
                    if event.get('target')!=rules['issue'] or event.get('actual_call') is not None: violation('synthetic_issue_target',n)
                elif observation and n in observation['instances']:
                    actual=observation['instances'][n]['call']
                    if event.get('actual_call')!=actual or event.get('target')!=actual['name']: violation('actual_issue_arguments_mismatch',n)
                    # Actual C uses the original native allocation. A renamed
                    # hypothetical address cannot be called applied/matched.
                    for i,a in enumerate(t['accesses']):
                        if a['space']=='LMEM' and plan['allocations'][plan['bindings'][n][i]]['native']!=a['native']:
                            violation('candidate_address_not_in_actual_C',n)
                rebuilt['events'].append({'kind':'issue','task':n})
            elif kind=='wait':
                rule=event.get('rule');covers=event.get('covers')
                if rule!=wanted.get('rule') or covers!=wanted.get('covers'): violation('wait_plan_coverage_changed',index)
                if not isinstance(covers,list) or len(covers)!=len(set(covers)) or not set(covers)<=set(issued):
                    violation('wait_covers_future_duplicate_or_invalid_task',index);continue
                specification=contract['waits'].get(rule)
                if specification is None: gap('wait_contract_missing',rule);continue
                if event.get('instruction_classes')!=specification['classes'] or any(tasks[n]['resource'] not in specification['classes'] for n in covers):
                    violation('wait_instruction_class_mismatch',index)
                if synthetic:
                    if event.get('coverage')!=rules['coverage'] or specification['coverage']!=rules['coverage']:
                        violation('wait_granularity_requires_new_plan_and_validation',index)
                    if rules['coverage']=='all_prior_tasks' and set(covers)!=set(issued): violation('global_wait_not_all_prior',index)
                else:
                    if event.get('coverage') is not None: violation('unadmitted_real_wait_granularity',index)
                    gap('real_wait_scope_reuse_and_host_visibility_unproven',index)
                    if observation and observation.get('wrapper_wait'):
                        expected=observation['wrapper_wait']
                        # Wrapper extractor uses suffix-relative offsets; the
                        # caller's actual C trace uses absolute artifact offsets.
                        claimed=event.get('actual_call')
                        if claimed is None or any(claimed.get(k)!=expected[k] for k in ('name','args')):
                            violation('actual_wait_arguments_mismatch',index)
                        if index!=len(plan['events'])-1 or set(covers)!=set(mapped_issue): violation('actual_wrapper_wait_position_or_coverage',index)
                if event.get('target')!=rules['wait']: violation('wait_target_mismatch',index)
                rights={k:admission['grants'].get('waits.'+str(rule)+'.'+k) for k in WAIT_RIGHTS}
                if not wire_equal(event.get('rights'),rights): violation('wait_rights_not_separately_admitted',index)
                rebuilt['events'].append({'kind':'wait','rule':rule,'covers':covers})
                if synthetic and 'descriptor_pool' in context:
                    rebuilt['events'][-1]['coverage_model'] = event.get('coverage')
            elif kind=='release':
                if event.get('allocation')!=wanted.get('allocation') or event.get('target')!='analysis.release': violation('release_mapping_mismatch',index)
                rebuilt['events'].append({'kind':'release','allocation':event.get('allocation')})
            else: gap('unsupported_mapping_event',kind)
        if not synthetic and observation and mapped_issue!=observation.get('issue_order'): violation('mapped_issue_order_not_actual_C')
        if not synthetic and observation and observation.get('structure') == 'MATCHED_SUPPORTED_C_STRUCTURE':
            # Inspect C in both directions: validating only waits present in
            # the mapping misses a candidate that omits the actual exit wait.
            if observation.get('wrapper_wait') and sum(e['kind']=='wait' for e in mapped)!=1:
                violation('actual_wrapper_wait_missing_or_duplicated')
            actual_order=[]
            for n in observation['issue_order']:
                if observation['instances'][n]['configurations']:
                    actual_order.append(('configure',n))
                actual_order.append(('issue',n))
            described_order=[(e['kind'],e.get('task')) for e in mapped if e['kind'] in ('configure','issue')]
            if described_order!=actual_order: violation('mapped_configuration_order_not_actual_C')
        # Reconstruct from checked mapping events, not producer summaries.
        replay=verify_plan(program,rebuilt,contract,context).as_dict()
        for row in replay['violations']: violation('mapped_plan:'+row['rule'],row)
        for row in replay['obligations']: gap('mapped_plan:'+row['rule'],row)
        if synthetic and not bad: structure='MATCHED_SYNTHETIC_EVENT_STRUCTURE'
        if not bad and not gaps and synthetic: checked=rebuilt
    except (ValueError,TypeError,KeyError,AttributeError,IndexError) as exc:
        violation('malformed_mapping_or_inputs',type(exc).__name__+': '+str(exc))
    payload={'status':'INVALID' if bad else 'UNKNOWN' if gaps else 'VALID_UNDER_CONTRACT',
             'structural_status':structure,'semantic_admission':'INVALID' if bad else 'UNKNOWN' if gaps else 'SYNTHETIC_ONLY',
             'execution_allowed':False,'backend_lowering':'NOT_IMPLEMENTED','compiler_only':True,
             'violations':bad,'obligations':gaps,'actual_C_observation':observation,'checked_event_plan':checked,
             'meaning':'mapping diagnostic, not an original-program numerical verdict or device permission'}
    return MappingResult(json.dumps(payload,sort_keys=True,allow_nan=False),inputs,mapping_hash)
