# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Explicit CPU-only tests via the guarded RV integration bootstrap."""
from unittest.mock import patch

from test_rv_execution_study_integration import request
from test_rv_mixed_integration import WORK, compile_one, digest, make, outcome, save
from tilelang.engine import rv_execution_layout


def faults():
    cfg = request('current', 'dependency')
    f = make(2, False)
    ordinary = compile_one('off', f).kernel_source
    assert ordinary == compile_one('explain', f, rv_taskgraph='explain').kernel_source
    choose = rv_execution_layout.choose
    held = []
    for fault in ('coordinated', 'input', 'result', 'drop', 'recover'):
        def injected(base, comparison, options):
            trials = comparison['trials']
            if fault == 'drop':
                trials.pop()
            if fault == 'coordinated':
                edges = trials[0]['conditional']['scenarios']['current']['edges']
                assert edges
                edges.clear()
            result = choose(base, comparison, options)
            if fault == 'input':
                trials[0]['measured']['active'] += 1
            if fault == 'coordinated':
                assert result['reason'] == 'strict_edge_reduction'
            if fault == 'result':
                result['selected'] = False
            held.append((base, result))
            return result

        with patch.object(rv_execution_layout, 'choose', injected):
            if fault != 'recover':
                art = compile_one(fault, f, rv_taskgraph='explain', rv_mixed_preview=cfg)
                assert art.kernel_source == ordinary
                m = art.rv_analysis['mixed_preview']
                save(WORK/(fault+'.json'), m)
                print(fault, m['diagnostics'], flush=True)
                assert 'selected' not in m and 'execution_export' not in m
                assert 'selection disagrees' in str(m['diagnostics'])
            else:
                g, row = outcome(fault, f, cfg, ordinary)
                m = g['mixed_preview']
                assert m['execution_choice']['selected'] == 'baseline'
                assert m['execution_export']['entity'] == digest(row)
                before = digest(m)
                held[-1][0]['shadow'].clear()
                held[-1][1]['chosen'].clear()
                assert digest(m) == before
                assert len(held) == 5
                print('same process recovery, detached output', flush=True)


if __name__ == '__main__':
    faults()
