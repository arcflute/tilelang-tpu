# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""CPU-only role alignment. No archived materials or runtime operations."""
import os
from unittest.mock import patch

from test_rv_scope_text_integration import inputs, scope, study, reject, WORK
from tilelang.engine import rv_load_reference as loads


def config(actions,end,**kw):
    return dict(scope(actions,end,**kw), load_reference=loads.VERSION)


def mismatch():
    f,c = inputs(2)
    cfg = config(2,32832)
    m = study('first',f,c,cfg)
    original = loads.describe

    def broken(*args):
        view = original(*args)
        view['roles'][0]['serial']['address'] = view['roles'][1]['serial']['address']
        return view

    with patch.object(loads, 'describe', broken):
        reject('forged',f,cfg,c,'load reference mismatch')
    recovered = study('recovered',f,c,cfg)
    assert recovered['native_scopes']['source']==m['native_scopes']['source']
    assert recovered['load_reference']['matching_addresses']==[False]*3


if __name__=='__main__':
    mismatch()
