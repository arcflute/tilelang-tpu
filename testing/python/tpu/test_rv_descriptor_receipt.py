# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Replayable semantic mutations on actual compiler-only V2 observations."""
from copy import deepcopy
from hashlib import sha256


def selected(g):
    m = g['mixed_preview']
    return next(a for a in [m['control']]+m['attempts'] if a['plan_digest']==m['selected'])


def probes(g, other, ordinary, K, S, O):
    m = g['mixed_preview']
    a = selected(g)
    sh = a['shadow']
    q = sh['rebound_plan']
    p, c, ctx = (m[k] for k in ('program','contract','context'))
    spec = dict(program=p,contract=c,context=ctx,requirements=a['requirements'],
                plan=next(r['plan'] for r in m['candidates'] if r['plan_digest']==m['selected']),
                placement={'budget':m['options']['placement_budget']})
    source = sh['schedule_source']
    name, reg = next(iter(q['load_tr'].items()))
    order = sh['allocated_facts']['source_tasks']
    index = order.index(name)
    report = {}
    actual = sh['schedule_analysis']
    tr, ld = 'rvt_tr(%d,'%reg, 'rvt_dma_ld(%d,'%reg

    def edit(label, replacements):
        changed = source
        for old,new in replacements:
            assert old in changed
            changed = changed.replace(old,new,1)
        # Update the observation including its operation fragments and source
        # identity. Require the register/operand checker to detect the change.
        assert changed!=source
        obs = deepcopy(actual)
        program = obs['lifecycle']
        program['scope']['code_id'] = 'generated-C-sha256:'+sha256(changed.encode()).hexdigest()
        events = obs['emission_events']
        for event in events:
            if event['kind']=='operation':
                for old,new in replacements:
                    event['emitted_c']=event['emitted_c'].replace(old,new)
        for task in program['tasks']:
            for old,new in replacements:
                task['source']['emitted_c']=task['source']['emitted_c'].replace(old,new)
        if label == 'paired_retarget':
            old = 'TR'+str(reg)
            for state in program['tasks'][index]['states']:
                if state['storage']=='state:'+old:
                    state['storage']='state:TR17'
            for rec in events+program['tasks'][index]['source']['descriptors']:
                if rec.get('register')==old:
                    rec['register']='TR17'
        code = dict(source=changed,events=events,format='rv-copy-add-C-v1')
        result = S.check_c(program,code,order,q,sh['storage_reference']['shadow_source'],
                           descriptor_pool=ctx['descriptor_pool'])
        assert result['status']=='INVALID', label
        report[label] = dict(input=K.digest([program,code]), violations=result['violations'],
                             status=result['status'])

    edit('definition_only', [(tr,'rvt_tr(17,')])
    edit('issue_only', [(ld,'rvt_dma_ld(17,')])
    edit('paired_retarget', [(tr,'rvt_tr(17,'),(ld,'rvt_dma_ld(17,')])
    edit('wrong_lhs_rhs', [('rvt_fadd(10, 8, 9)', 'rvt_fadd(10, 9, 8)')])
    edit('wrong_round', [('rvt_cfg_round_mode(0)', 'rvt_cfg_round_mode(1)')])
    edit('wrong_satu', [('rvt_cfg_satu(0, false)', 'rvt_cfg_satu(1, false)')])
    line = next(x for x in source.splitlines() if tr in x)
    edit('lost_stride', [(line,line.replace('FREE_LAYOUT','HW_ALIGN_LAYOUT'))])
    last = [x for x in source.splitlines() if '__tilelang_shadow_wait(' in x][-1]
    edit('missing_drain', [(last,' '*len(last))])
    code = dict(source=source,events=actual['emission_events'],format='rv-copy-add-C-v1')
    result = S.check_c(actual['lifecycle'],code,order,q,sh['storage_reference']['shadow_source'])
    assert result['status']=='INVALID'
    report['no_explicit_pool'] = result['violations']
    for label in ('wrong_generation','same_number','borrow_other','fake_permission','native_span',
                  'wrong_owner','wrong_source','unbound_drain'):
        value = deepcopy(sh)
        d = value['native_descriptor']
        task = next(x for x in d if x.get('task')==name)
        if label=='wrong_generation':
            task['node_index']='0'
        if label=='same_number':
            value['rebound_plan']['load_tr'][name]=9
        if label=='borrow_other':
            value['native_descriptor']=deepcopy(selected(other)['shadow']['native_descriptor'])
        if label=='fake_permission':
            value['execution_allowed']=True
        if label=='native_span':
            task['span']+='1'
        if label=='wrong_owner':
            value['descriptor_ownership']='PROVED'
        if label=='wrong_source':
            value['allocated_facts']['source_tasks'].reverse()
        if label=='unbound_drain':
            d[-1]['covers']=''
        result = K.check_result(g,spec,value,ordinary,m['source_identity'])
        assert result['status']=='INVALID',label
        report[label]=result['violations']
    for label in ('source_reusable','target_reusable','target_visible_to','configuration_reusable'):
        contract = deepcopy(c)
        del contract['waits']['all']['facts'][label]
        weak = O.staged_check(g, dict(spec,contract=contract), sh, m['options'])
        assert weak['status']=='UNKNOWN',weak
        report[label]=weak
    return report
