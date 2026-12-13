# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Small syntax tests. Integration cases also check the complete assigned program."""
import importlib
import unittest

from test_rv_mixed import pkg

V = importlib.import_module(pkg.__name__+'.rv_scope_text_check')


class ScopeReader(unittest.TestCase):
    cuts = [dict(marker=2, pending=[0]), dict(marker=7, pending=[1,2]),
            dict(marker=10, pending=[3])]
    w = '  __tilelang_shadow_wait({});\n'
    opening = '  __tilelang_shadow_scope_open(0);\n'
    closing = '  __tilelang_shadow_scope_close(1);\n'
    data = '  stride_init();\n  configure();\n  load();\n  configure();\n  add();\n'
    head = V.MIXED_GUARD + '  load();\n' + w.format(2)
    tail = w.format(7)+'  store();\n'+w.format(10)+'  wrapper();\n'
    original = head + data + tail
    text = head + opening + data + closing + tail

    def recover(self,text):
        return V.recover(self.original,text,self.cuts,'physical')

    def test_return_to_marker(self):
        self.assertEqual(self.recover(self.original),[])
        self.assertEqual(self.recover(self.text),[
            dict(kind='open',id='control/0',left=2,right=3,group=1,artifact='physical'),
            dict(kind='close',id='control/1',left=6,right=7,group=1,artifact='physical')])

    def test_guard_and_unrelated_bytes(self):
        for key in ('#error','stride_init','load','configure','wrapper','wait(10)','scope_close'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.recover(self.text.replace(key,'changed',1))
        for extra in ('// ', '/* */ ', '  execute();\n', '  __tilelang_shadow_scope_open(0);\n'):
            with self.assertRaises(ValueError):
                self.recover(self.text.replace(self.opening,extra+self.opening))

    def test_position_order_and_generation(self):
        for text in (
                self.text.replace('(0);','(00);'), self.text.replace('(1);','(0);'),
                self.head+self.closing+self.data+self.opening+self.tail,
                self.head+self.opening+self.data+self.tail+self.closing,
                self.head+self.opening+self.closing+self.data+self.tail,
                self.text.replace(self.closing,''),
                self.text.replace(self.opening,'').replace('  load();\n  configure', '  load();\n'+self.opening+'  configure')):
            with self.assertRaises(ValueError):
                self.recover(text)
