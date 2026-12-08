# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Pure finite authorization/contract tests; no model or compiler library."""
from test_rv_plan_verify import C
from copy import deepcopy
import importlib
import json
import unittest
E=importlib.import_module('_rv_plan_unit.rv_model_experiment')
B=importlib.import_module('_rv_plan_unit.rv_model_binding')
M=importlib.import_module('_rv_plan_unit.rv_model_contracts')


class BatchTests(unittest.TestCase):
    def test_budget_snapshot_and_limits(self):
        matrix=[{'run_id':str(i),'role':'C' if i%2 else 'R'} for i in range(16)]
        b=E.model_batch_budget('test',matrix,entries=16,kernels=16,units=112)
        matrix[0]['role']='C'
        self.assertEqual(b.as_dict()['matrix'][0]['role'],'R')
        for key,value in [('units',111),('entries',15),('kernels',15),('units',True)]:
            kw=dict(entries=16,kernels=16,units=112);kw[key]=value
            with self.assertRaises(ValueError):E.model_batch_budget('test',matrix,**kw)
        with self.assertRaises(ValueError):
            E.model_batch_budget('test',[{'run_id':'a','role':'R'},{'run_id':'a','role':'C'}],entries=2,kernels=2,units=14)

    def test_old_and_new_permission_domains_not_interchangeable(self):
        req={'domain':'isolated_cmodel','hardware_allowed':False}
        old=E.ModelExperimentPermit(json.dumps({'request_digest':C.digest(req)}))
        batch=E.model_batch_budget('new',[{'run_id':'a','role':'R'}],entries=1,kernels=1,units=7)
        with self.assertRaises(PermissionError):E.require_current_case_permission(old,req,batch)
        new=E.ModelCasePermit(json.dumps({'request_digest':C.digest(req),'batch_digest':C.digest(batch.as_dict())}))
        with self.assertRaises(PermissionError):E.require_current_permission(new,req)
        changed=E.model_batch_budget('different',[{'run_id':'a','role':'R'}],entries=1,kernels=1,units=7)
        with self.assertRaises(PermissionError):E.require_current_case_permission(new,req,changed)

    def test_partial_provider_is_exact_and_model_only(self):
        scope={'target':'tpu -mcpu=bm1690e','programming_model':'rv','runtime_mode':'cmodel',
               'sdk_id':'reviewed-model-builds-sha256:'+C.digest(B.REVIEWED_BUILDS),'code_id':'exact'}
        contract=M._contract(scope,'program-fingerprint',B.REVIEWED_BUILDS)
        ctx={'domain':'real','scope':scope,'model_execution_conditions':dict(M.CONDITIONS)}
        self.assertTrue(M.valid_provider(contract,ctx))
        self.assertTrue(C.known(contract['waits']['all']['facts']['source_reusable'],contract))
        self.assertEqual(C.known(contract['waits']['all']['facts']['target_visible_to'],contract),['device'])
        for name in ('effects_complete','configuration_capture_at_issue','physical_resource_mapping'):
            self.assertIsNone(C.known(contract['facts'][name],contract))
        for key,value in [('runtime_mode','pcie'),('sdk_id','other'),('target','tpu -mcpu=bm1690')]:
            wrong=deepcopy(contract);wrong['scope'][key]=value
            self.assertFalse(M.valid_provider(wrong))
        for key,value in [('FORBID_CMD_EXECUTE','1'),('DUMP_CMD','0')]:
            wrong=deepcopy(ctx);wrong['model_execution_conditions'][key]=value
            self.assertFalse(M.valid_provider(contract,wrong))
        wrong=deepcopy(contract);wrong['facts']['effects_complete']=C.fact(True,'EVIDENCE_SUPPORTED',['caller'])
        self.assertIsNone(C.known(wrong['facts']['effects_complete'],wrong))


if __name__=='__main__':unittest.main()
