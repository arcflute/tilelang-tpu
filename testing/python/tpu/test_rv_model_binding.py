# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Pure compiler tests. No TVM/SDK import, model init or device access."""
from test_rv_plan_verify import C
import importlib
import unittest
from copy import deepcopy
B=importlib.import_module('_rv_plan_unit.rv_model_binding')
E=importlib.import_module('_rv_plan_unit.rv_model_experiment')

class BindingTests(unittest.TestCase):
    def setUp(self):
        self.scope={'target':'tpu -mcpu=bm1690e','programming_model':'rv',
            'sdk_id':'reviewed-model-builds-sha256:'+C.digest(B.REVIEWED_BUILDS),
            'runtime_mode':'cmodel','code_id':'reference'}
        self.r=B.bound_rules(self.scope,B.REVIEWED_BUILDS)
    def test_new_rule_preserves_separate_unknown_semantics(self):
        B.validate_bound_rules(self.r,self.scope)
        self.assertIsNone(C.known(C.fact(True,'EVIDENCE_SUPPORTED',['reviewed hash']),C.unknown_contract(self.scope)))
        self.assertIsNone(self.r['coverage_admitted']);self.assertFalse(self.r['execution_allowed'])
    def test_tag_width_engine_zero_and_changed_rule(self):
        for field,value in [('tag','0'),('tag','4294967296'),('tag','-1'),('tag','True'),('engine','1'),('engine','2')]:
            r=deepcopy(self.r);r['parameters'][0][field]=value
            with self.assertRaises(ValueError):B.validate_bound_rules(r,self.scope)
        r=deepcopy(self.r);r['version']='changed'
        with self.assertRaises(ValueError):B.validate_bound_rules(r,self.scope)
    def test_no_hash_or_document_label_grants_other_sdk_or_board(self):
        for key,value in [('runtime_mode','pcie'),('sdk_id','claimed-compatible'),('target','synthetic:test')]:
            s=deepcopy(self.scope);s[key]=value
            with self.assertRaises(ValueError):B.bound_rules(s,B.REVIEWED_BUILDS)
        b=deepcopy(B.REVIEWED_BUILDS);b['engine']='a'*64
        with self.assertRaises(ValueError):B.bound_rules(self.scope,b)
    def test_mutable_catalog_cannot_change_reviewed_builds(self):
        old=deepcopy(B.REVIEWED_BUILDS)
        try:
            B.REVIEWED_BUILDS['engine']='f'*64
            with self.assertRaises(ValueError):B.check_builds(B.REVIEWED_BUILDS)
            B.check_builds(old)
        finally:B.REVIEWED_BUILDS.clear();B.REVIEWED_BUILDS.update(old)
    def test_lookalike_or_conflicting_target_rejected(self):
        for target in ('tpu -mcpu=bm1690e-other','tpu -mcpu=bm1690e -mcpu=other',
                       'tpu -mcpu=bm1690e -tpu-programming-model=tpukernel'):
            scope=deepcopy(self.scope);scope['target']=target
            with self.assertRaises(ValueError):B.bound_rules(scope,B.REVIEWED_BUILDS)
    def test_actual_aliases_and_regions(self):
        B.check_actual_regions([(0x1000,512),(0x1200,512)])
        for regions in ([(0x1000,512),(0x1100,512)],[(0,128)],[(10,-2)],[(2**64-1,3)],[(True,32)]):
            with self.assertRaises(ValueError):B.check_actual_regions(regions)
    def test_permission_mutation_fails(self):
        import json
        req={'domain':'isolated_cmodel','hardware_allowed':False,'identities':{'harness':'a'}}
        p=E.ModelExperimentPermit(json.dumps({'request_digest':C.digest(req)}))
        E.require_current_permission(p,req)
        for k,v in [('domain','pcie'),('hardware_allowed',True),('identities',{'harness':'b'})]:
            changed=deepcopy(req);changed[k]=v
            with self.assertRaises(PermissionError):E.require_current_permission(p,changed)

if __name__=='__main__':unittest.main()
