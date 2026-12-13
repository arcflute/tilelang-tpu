# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
from test_rv_prefix_integration import request,inputs,verified,reject
from tilelang.engine.rv_address_feedback import PRUNED_VERSION


def settings(actions, end, **kw):
    cfg = request(actions, end, **kw)
    cfg['address_study']['version'] = PRUNED_VERSION
    return cfg


if __name__=='__main__':
    f,c = inputs(2, True)
    m, receipt = verified('chain',f,settings(4,32832,budget=320),c)
    x = m['address_comparison']['study']
    assert x['attempts']<=4096 and len(x['finalists'])<=2
    print(x['domain'],flush=True)
    assert m['execution_choice']['selected']!='baseline'
    assert not x['limited'] and x['domain']['original']>4096
    assert receipt['shadow']['actual_addresses']==m['execution_export']['positions']
