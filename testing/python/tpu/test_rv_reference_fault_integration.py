# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Final export faults after real role replay. Ordinary C is immutable."""
from unittest.mock import patch
from test_rv_role_layout_integration import request, inputs, check, reject, WORK
from test_rv_mixed_integration import save
from tilelang.engine import rv_role_layout as anchor
from tilelang.engine.rv_contracts import digest


if __name__ == '__main__':
    f,c = inputs(2)
    opts = request(2,32832)
    first = check('initial',f,c,opts)
    generate = anchor.compare
    captured = {}

    def tamper(*args):
        data = generate(*args)
        captured['actual'] = digest(data)
        trial = data['trial']
        trial['conditional']['scenarios']['current']['edges'].clear()
        data['choice']['chosen']['edges'].clear()
        data['export'].update(entity=digest(trial),decision=digest(data['choice']))
        captured['changed'] = digest(data)
        return data

    with patch.object(anchor,'compare',tamper):
        reject('joint_rewrite',f,opts,c,'role assignment changed')
    assert captured['actual'] != captured['changed']
    save(WORK/'fault_ids.json',captured)
    again = check('recovered',f,c,opts)
    assert first['native']['source']==again['native']['source']
