# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Opt-in live compiler suite, only through the isolated rv_offline harness."""
import os
from unittest.mock import patch

from test_rv_mixed_integration import make, compile_one, options, outcome, save, WORK, calls

SPLIT = dict(class_limits={'tensor_dma': 1, 'tensor_arithmetic': 1})


def run():
    suite = os.getenv('RV_STAGE_SET', 'primary')
    families = {
        'primary': [(2, [('add2', {}), ('dma2', SPLIT), ('reverse2', dict(prefer_load=True)),
                         ('held2', dict(scenario='P0')), ('capture2', dict(scenario='P2'))]),
                    (5, [('add5', {}), ('dma5', SPLIT), ('reverse5', dict(prefer_load=True)),
                         ('tight5', dict(budget=192)), ('serial5', dict(credits=1))])],
        'other': [(1,[('add1',{})]), (2,[('chain2',dict(budget=320))]),
                  (3,[('add3',{})]), (4,[('holdout4',{})])],
        'limit': [(8,[('add8',{}), ('fallback8',dict(attempts=1))])],
        'recovery': [(2,[('recovered',{})])],
    }
    for n, cases in families[suite]:
        f = make(n, cases[0][0]=='chain2')
        baseline = compile_one('off', f).kernel_source
        assert compile_one('explain',f,rv_taskgraph='explain').kernel_source == baseline
        if suite == 'limit':
            fixed = compile_one('fixed',f,rv_taskgraph='explain',rv_mixed_preview=options())
            assert fixed.kernel_source == baseline
            fixed = fixed.rv_analysis
            save(WORK/'fixed8.json',fixed)
            m = fixed['mixed_preview']
            assert m['search']['limited'] and not m.get('selected')
        if suite == 'recovery':
            with patch('tilelang.engine.rv_mixed_completion.staged_check',side_effect=ValueError('injected')):
                failed = compile_one('fault',f,rv_taskgraph='explain',
                                     rv_mixed_preview=options(adaptive=True))
                assert failed.kernel_source == baseline
                result = failed.rv_analysis['mixed_preview']
                save(WORK/'fault.json',result)
                assert 'selected' not in result and 'injected' in str(result['diagnostics'])
        for name, kw in cases:
            graph, picked = outcome(name,f,options(adaptive=True,**kw),baseline)
            m = graph['mixed_preview']
            assert m['search']['attempts'] <= m['options']['attempts'] <= 4096
            for row in (picked,m['control']):
                check = row['staged']
                assert check['status']=='VALID_UNDER_CONTRACT' and check['terminals']
                assert check['completion_orders']==check['atomic']['permutations']
                assert check['case']['groups']==row['measured']['order']
            if kw.get('class_limits'):
                assert all(max(r['metrics']['peak_by_class'].values())<=1
                           for r in m['candidates'] if r['eligible'])
                assert picked['measured']['cross'] > 0
            if name == 'fallback8':
                assert m['baseline_selected'] and m['search_stop']=='SEARCH_LIMIT'
            if name in ('add2','add5','add8','holdout4'):
                assert picked['measured']['cross'] > 0
            print('staged', name, picked['staged']['states'], picked['staged']['transitions'],
                  m['search']['attempts'], m['baseline_selected'], flush=True)
    print('PASS',suite,len(calls))


run()
