# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Mutate actual C, including cases with consistently changed sidecar text.

The IR's buffers/regions/native geometry remain unchanged. These tests must
detect mismatches without relying solely on an old artifact SHA or fragment.
"""
from copy import deepcopy
import re


def check_actual_C_negatives(program, source, records, inspector, sha):
    tests=[
        ('stride_helper',lambda s:s.replace('tpu_aligned_stride(&x.stride, 0, &x.shape, DT_FP16)',
                                            'tpu_aligned_stride(&x.stride, 0, &x.shape, DT_INT8)',1)),
        ('hidden_assignment',lambda s:s.replace('rvt_dma_ld(9, 32);','x.addr = 128;\n  rvt_dma_ld(9, 32);',1)),
        ('descriptor_shape_origin',lambda s:s.replace('.c=A.shape.c','.c=x.shape.c',1)),
        ('descriptor_stride_origin',lambda s:s.replace('(int *)&A.stride','(int *)&x.stride',1)),
        ('GMEM_stride',lambda s:re.sub(r'\.stride = \{\d+, \d+, \d+, 1\}', '.stride = {1, 1, 1, 1}',s,count=1)),
        ('lanemask_expression',lambda s:s.replace('rvt_cfg_lanemask(gdma_get_lane_mask())','rvt_cfg_lanemask(0)',1)),
        ('zero_times_side_effect',lambda s:s.replace('(0) * x.stride.c','0 * hidden_call()',1)),
    ]
    results=[]
    for label,mutate in tests:
        changed=mutate(source)
        assert changed!=source,label+' did not mutate C'
        p=deepcopy(program); recs=deepcopy(records)
        p['scope']['code_id']='generated-C-sha256:'+sha(changed)
        for t in p['tasks']:
            t['source']['emitted_c']=mutate(t['source']['emitted_c'])
        for rec in recs:
            if 'emitted_c' in rec: rec['emitted_c']=mutate(rec['emitted_c'])
        result=inspector(p,{'source':changed,'events':recs,'format':'rv-copy-add-C-v1'})
        results.append({'mutation':label,'result':result})
    return results
