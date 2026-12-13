# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Explicit compiler-only prefix tests on the final physical placement."""
from unittest.mock import patch

from test_rv_control_integration import config, observe
from test_rv_mixed_integration import WORK, compile_one, make, save
from tilelang.engine import rv_mixed_prefix, rv_mixed_prefix_check


def request(actions, limit, **kwargs):
    return dict(config(actions, limit, **kwargs), prefix_study=rv_mixed_prefix_check.VERSION)


def inputs(n, chain=False):
    f = make(n, chain)
    c = compile_one('off',f).kernel_source
    assert compile_one('explain',f,rv_taskgraph='explain').kernel_source == c
    return f,c


def verified(label, f, cfg, ordinary):
    m,chosen = observe(label,f,cfg,ordinary)
    if 'text' in m['snapshot']:
        (WORK/label/'overlay.txt').write_text(m['snapshot']['text'])
    prefix = m['wait_prefix']
    assert prefix['real']=='UNKNOWN' and prefix['execution_allowed'] is False
    assert [x['marker'] for x in prefix['cuts']]==[w['event_id'] for w in chosen['shadow']['C_check']['waits']]
    assert prefix['cuts'][-1]['prefix']==chosen['staged']['case']['prefixes'][-1]
    return m,chosen


def reject(label,f,cfg,c,why):
    result = compile_one(label,f,rv_taskgraph='explain',rv_mixed_preview=cfg)
    assert result.kernel_source == c
    m = result.rv_analysis['mixed_preview']
    save(WORK/(label+'.json'),m)
    assert not {'selected','execution_export','native_scopes'}.intersection(m)
    assert why in str(m['diagnostics']),m['diagnostics']


if __name__=='__main__':
    f,c = inputs(2)
    cfg = request(2,32832)
    generate = rv_mixed_prefix.describe

    def defective(*args):
        prefix = generate(*args)
        prefix['cuts'][1]['prefix'].pop()
        return prefix

    with patch.object(rv_mixed_prefix,'describe',defective):
        reject('damaged',f,cfg,c,'prefix verification')
    m,_ = verified('pair',f,cfg,c)
    assert [x['total'] for x in m['wait_prefix']['cuts']]==[
        [0,1],[0,2],[1,3],[1,4],[1,5],[2,5],[2,6]]
    # Also challenge the standalone reader with fresh hashes. The caller
    # cannot authorize a stage or substitute a Boolean for a terminal count.
    from tilelang.engine.rv_contracts import digest
    import json
    graph = json.loads((WORK/'pair'/'analysis.json').read_text())
    receipt = m['address_comparison']['trials'][m['execution_choice']['selected']]
    root = next(v['plan'] for v in m['candidates'] if v['plan_digest']==m['selected'])
    spec = dict(program=m['program'], plan=root, context=m['context'], contract=m['contract'],
                requirements=receipt['requirements'], placement={'budget':m['options']['placement_budget']})
    for change in (dict(terminals=True),dict(terminals=1.0),dict(execution_allowed=True)):
        altered = dict(receipt,staged={**receipt['staged'],**change})
        exported = dict(m['execution_export'],entity=digest(altered))
        report = dict(m['wait_prefix'],binding=digest([rv_mixed_prefix_check.VERSION,altered,exported]))
        assert rv_mixed_prefix_check.check(
            graph,spec,altered,m['options'],exported,report)=='INVALID'
