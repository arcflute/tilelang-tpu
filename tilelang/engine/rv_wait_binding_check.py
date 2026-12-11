# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Independent source, prefix and actual-C checks for conditional model waits.

No mapping producer, event consumer or emitter is called to obtain answers.
The fixed rule is a review input; it never instantiates its runtime predicates.
"""
from copy import deepcopy
import re
from .rv_contracts import digest, unknown_contract
from .rv_model_binding import check_builds
from .rv_mapping_types import wire_equal
from .rv_wait_binding import RULE, GUARD, reviewed_rule


def prefixes(program, plan):
    """Derive previous-completed and newly-covered sets from issue positions.

These are conditional theorem terms, NOT observed queue IDs or completions.
"""
    tasks={t['name'] for t in program['tasks']};issued=[];completed=[];rows=[];bad=[]
    try:
        es=plan['events']
        if not 3<=len(es)<=128 or not 1<=len(tasks)<=32:raise ValueError('finite prefix budget')
        i=0
        while i<len(es):
            e=es[i]
            if e['kind']=='configure':
                n=e['task']
                if n not in tasks or n in issued or i+1==len(es) or es[i+1]!={'kind':'issue','task':n}:
                    raise ValueError('task coverage or adjacent configure/issue')
                issued.append(n);i+=2;continue
            if e['kind']!='wait' or i==0 or es[i-1]['kind']!='issue':
                raise ValueError('unknown event or non-issue wait boundary')
            if (e.get('coverage_model')!='all_prior_tasks' or e.get('rule')!='all'
                    or len(e['covers'])!=len(set(e['covers'])) or set(e['covers'])!=set(issued)):
                raise ValueError('wait does not cover exactly the actual issue prefix')
            rows.append({'event_id':i,'after_issues':len(issued),'covers':list(issued),
                         'previously_completed_if_conditions_hold':list(completed),
                         'newly_covered_if_conditions_hold':issued[len(completed):],
                         'snapshot_term':'coherent_base + submitted_descriptor_prefix',
                         'period':'same_symbolic_no_reset_period','runtime_values_observed':False})
            completed=list(issued);i+=1
        if set(issued)!=tasks or es[-1]['kind']!='wait':raise ValueError('incomplete tasks/final drain')
        stores=[t['name'] for t in program['tasks'] if t['accesses'][1]['space']=='GMEM']
        if [n for n in issued if n in stores]!=stores:raise ValueError('store order')
    except (KeyError,TypeError,ValueError,IndexError) as exc:bad.append(str(exc))
    return {'status':'INVALID' if bad else 'VALID_UNDER_CONTRACT','violations':bad,'waits':rows,
            'condition_instance_status':'UNKNOWN','execution_allowed':False}


def check_binding(analysis, spec, shadow, observation, rule, source_identity):
    from .rv_copy_contracts import copy_subset
    from .rv_storage_requirements import check_storage_requirements
    from .rv_shadow_schedule_check import check_relation
    from .rv_shadow_check import check_addresses, check_facts
    bad=[];relation={};prefix={}
    try:
        p,q,c,ctx=(observation[k] for k in ('program','plan','contract','context'))
        check_builds(rule['builds'])
        if not wire_equal(rule,reviewed_rule(p['scope'],rule['builds'])):raise ValueError('reviewed rule modified')
        original=deepcopy(analysis['lifecycle']);scope=deepcopy(original['scope'])
        scope['sdk_id']='reviewed-model-builds-sha256:'+digest(rule['builds'])
        original['scope']=scope
        if not wire_equal(p,original):raise ValueError('original real program/dependencies altered')
        if ctx.get('domain')!='real':raise ValueError('real observation domain')
        expected_ctx=deepcopy(analysis['verification_context'])
        expected_ctx['scope']=scope;expected_ctx['resources']['scope']=scope
        expected_ctx['resources']['program_digest']=digest(p)
        if not wire_equal(ctx,expected_ctx):raise ValueError('synthetic resource/condition leakage')
        if not wire_equal(c,unknown_contract(scope,sorted({t['operation'] for t in p['tasks']}))):
            raise ValueError('uninstantiated theorem cannot grant actual contract rights')
        copy_subset(p)
        from .rv_lifecycle import original_plan
        original_q=original_plan(p)
        for key in set(original_q)-{'events','bindings','allocations'}:
            if not wire_equal(q.get(key),original_q[key]):raise ValueError('original plan identity/dependencies altered:'+key)
        sp,sq,sc,sx=(spec[k] for k in ('program','plan','contract','context'))
        req=check_storage_requirements(sp,sq,sc,sx,analysis['allocation_use_index'],
                                       analysis['lifecycle'],spec['requirements'])
        if req['structural_status']!='MATCHED_REQUIREMENTS':raise ValueError('request/source correspondence')
        reference=shadow['storage_reference']
        stored=check_facts(reference['original_facts'],reference['shadow_facts'],analysis['lifecycle'],
                           analysis['allocation_use_index'],spec['requirements'],reference['provenance'])
        if stored['status']=='INVALID':raise ValueError('original/shadow storage correspondence')
        relation=check_relation(shadow['reference_facts'],shadow['allocated_facts'],sp,shadow['rebound_plan'],
                                sc,sx,shadow['allocated_event_binding'])
        if relation['status']!='VALID_UNDER_CONTRACT':raise ValueError('actual source/event relation')
        if digest(shadow['schedule_after_address'])!=shadow['allocated_facts']['IR_digest']:
            raise ValueError('actual IR changed')
        addr=check_addresses(shadow['native_problem'],shadow['actual_addresses'],shadow['allocated_facts'],
                             stored['slot_to_owner'],shadow['allocation_limits'])
        if addr['status']=='INVALID':raise ValueError('actual native slot relation')
        for use in spec['requirements']['uses']:
            bid=q['bindings'][use['task']][use['operand']]
            owner=stored['slot_to_owner'][use['slot']]
            geometry=q['allocations'][bid]['native']
            problem=shadow['native_problem']
            expected={'address':shadow['actual_addresses'][owner],
                      'bytes_per_lane':problem['buffers'][owner]['size'],
                      'alignment':problem['alignment'],'bank_bytes':problem['bank_size'],
                      'bank_count':problem['bank_count']}
            if any(geometry.get(k)!=v for k,v in expected.items()):
                raise ValueError('binding is not the actual slot allocation')
        if not wire_equal(q['bindings'],shadow['rebound_plan']['bindings']):raise ValueError('binding changed')
        if set(q['allocations'])!=set(shadow['rebound_plan']['allocations']):raise ValueError('allocation set')
        for bid,a in q['allocations'].items():
            old=shadow['rebound_plan']['allocations'][bid]
            if {k:v for k,v in a.items() if k!='native'}!={k:v for k,v in old.items() if k!='native'}:
                raise ValueError('allocation object/version')
            if a['space']=='LMEM':
                expected=shadow['actual_native_by_binding'].get(bid)
                if expected is None:
                    expected=next(x['native'] for t in p['tasks'] for x in t['accesses'] if x['storage']==a['object'])
                if not wire_equal(a['native'],expected):raise ValueError('native geometry or synthetic precision leak')
            elif a['native'] is not None:raise ValueError('global native invention')
        for a,b in zip(q['events'],shadow['rebound_plan']['events']):
            keys=('kind','task') if b['kind']!='wait' else ('kind','rule','covers','coverage_model')
            if not wire_equal(a,{k:b[k] for k in keys}):raise ValueError('event changed')
        if len(q['events'])!=len(shadow['rebound_plan']['events']):raise ValueError('event count')
        if (not source_identity or not wire_equal(source_identity,shadow['source_identity'])
                or any(not re.fullmatch('[0-9a-f]{64}',source_identity.get(k,'')) for k in ('compiler_sha256','tvm_sha256'))):
            raise ValueError('compiler/TVM source identity')
        prefix=prefixes(p,q)
        bad.extend(prefix['violations'])
    except (ValueError,KeyError,TypeError,IndexError,StopIteration) as exc:bad.append(str(exc))
    return {'status':'INVALID' if bad else 'UNKNOWN','structure':'MISMATCH' if bad else 'MATCHED_REAL_SOURCE_AND_NATIVE',
            'violations':bad,'prefix':prefix,'local_rule':'CONDITIONAL_MODEL_ONLY' if not bad else 'UNBOUND',
            'instantiated_rights':[],'entry_conditions_status':'UNKNOWN',
            'inputs':digest([analysis,spec,shadow,observation,rule,source_identity]),'execution_allowed':False}


def check_c(program, code, source_tasks, plan, reference_source, rule):
    """Dedicated SDK-call grammar; old UNBOUND checker is unchanged.

Only exact, counted body statements are structurally projected to the existing
marker grammar. Every position remains checked against actual emitted groups.
This is an observer projection, never a way to generate a candidate.
"""
    from . import rv_shadow_schedule_check as old
    from .rv_c_observation import closing
    from .rv_evidence import raw_sha
    bad=[];checked={};rows=[]
    try:
        if not wire_equal(rule,reviewed_rule(rule['scope'],rule['builds'])):raise ValueError('fixed rule changed')
        s=code['source']
        if not s.startswith(GUARD):raise ValueError('unconditional conditional-model guard missing')
        if program['scope']['code_id']!='generated-C-sha256:'+raw_sha(s):raise ValueError('raw C identity')
        name=program['tasks'][0]['origin'].split('/')[0]
        sig=re.search(r'\bvoid\s+'+re.escape(name)+r'\([^)]*\)\s*\{',s)
        if not sig:raise ValueError('kernel function')
        begin=sig.end();end=closing(s,begin-1,'{','}')
        masked=re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"',lambda m:' '*len(m[0]),s,flags=re.S)
        pattern=re.compile(r'(?m)^  rvt_sync_i\(0, 0\);\n')
        matches=[m for m in pattern.finditer(masked) if begin<=m.start()<m.end()<=end]
        body=s[begin:end]
        if body.count('rvt_sync_i')!=len(matches) or '__tilelang_shadow_wait' in s:
            raise ValueError('unrecognized/forged body wait')
        ids=[i for i,e in enumerate(plan['events']) if e['kind']=='wait']
        if len(matches)!=len(ids):raise ValueError('body wait count/final drain')
        # Known statements only, each individually accounted for. No generic
        # wait stripping, unknown-call acceptance, or emitter-provided answers.
        projected=s
        for match,i in reversed(list(zip(matches,ids))):
            projected=projected[:match.start()]+f'  __tilelang_shadow_wait({i});\n'+projected[match.end():]
        projected=old.GUARD+projected[len(GUARD):]
        logs=deepcopy(code['events']);actual_logs=[e for e in logs if e['kind']=='shadow_model_wait']
        if len(actual_logs)!=len(ids):raise ValueError('native wait log count')
        for e,i in zip(actual_logs,ids):
            for k,v in {'event_id':str(i),'rule':RULE,'tag':'0','engine':'0',
                        'coverage':'all_prior_tasks','binding':'CONDITIONAL_MODEL_ONLY'}.items():
                if e.get(k)!=v:raise ValueError('native log/C/rule mismatch')
            e.update(kind='shadow_wait',binding='UNBOUND')
        p=deepcopy(program);p['scope']['code_id']='generated-C-sha256:'+raw_sha(projected)
        checked=old.check_c(p,{**code,'source':projected,'events':logs},source_tasks,plan,reference_source)
        if checked['status']=='INVALID':raise ValueError('independent actual C structure/event mismatch')
        rows=checked['waits']
    except (ValueError,KeyError,TypeError,IndexError) as exc:bad.append(str(exc))
    return {'status':'INVALID' if bad else 'VALID_UNDER_CONTRACT','violations':bad,
            'waits':rows,'actual_C_check':checked,'raw_text_identity':digest(code),
            'local_wait_mapping':'CONDITIONAL_MODEL_ONLY' if not bad else 'UNBOUND',
            'conditions_established':'UNKNOWN','instantiated_rights':[],'execution_allowed':False}
