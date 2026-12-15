# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Synthetic fixtures only. The preserved model receipts are validated separately."""
import unittest
from rv_receipt_checks import registration, integer
from functools import partial


class Registration(unittest.TestCase):
    def test_strict_integer(self):
        self.assertTrue(integer(0,0,0))
        self.assertFalse(integer(False,0,0))

    def test_return_balance(self):
        check = partial(registration, constructor_digest="1"*64)
        target = 'main_kernel_wrapper'
        witness = dict(code_sha="1"*64,
                       object='test',fn='tpu_kernel_register_main_kernel',
                       init=[[0,1,'tpu_kernel_register_main_kernel',0]],size=25,
                       entry='main_kernel',rel=[[7,42,target,-4],[16,2,'.LC2',-4],
                                                 [21,4,'tpu_register_kernel_func',-4]])
        ret = [4,1,'ret','',None]
        save = [1,1,'push','rbx',None]
        restore = [3,1,'pop','rbx',None]
        doc = dict(object='test',startup=target,code={
            target:[[0,4,'endbr64','',None],[4,5,'jmp','','main_kernel']],
            'fw_log':[[0,4,'endbr64','',None],ret],
            'example':[ret],'main_kernel':[save,restore,ret]})
        check(doc,witness)
        with self.assertRaises(ValueError):
            check(doc, dict(witness, code_sha="0"*64))
        witness["init"][0][1] = True
        with self.assertRaises(ValueError):
            check(doc, witness)
        witness["init"][0][1] = 1
        restore[3] = 'rbp'
        with self.assertRaises(ValueError):
            check(doc,witness)
        restore[3] = 'rbx'
        doc['startup'] = 'fw_log'
        with self.assertRaises(ValueError):
            check(doc,witness)
