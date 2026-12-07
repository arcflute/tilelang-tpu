# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Compiler-only test bootstrap. Run with Python -S -B; never execute a kernel.

Package shells avoid convenience imports (Torch/JIT). Compiler passes, frontend,
lower() and C++ codegen remain the real checkout implementation. Only unused
Torch parameter conversion is replaced with a rejecting stub.
"""
import argparse
from pathlib import Path
import os
import sys


def setup():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['analyze'], default='analyze')
    for name in ('repo', 'compiler-lib', 'tvm-lib', 'python-site', 'work-dir'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    root, work = Path(args.repo).resolve(), Path(args.work_dir).resolve()
    compiler, tvmlib = Path(args.compiler_lib).resolve(), Path(args.tvm_lib).resolve()
    site = Path(args.python_site).resolve()
    if not sys.flags.no_site or not sys.dont_write_bytecode:
        raise RuntimeError('offline runner requires Python -S -B')
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)  # TVM pickle_memoize uses a relative cache directory.
    for key, value in {'TVM_LIBRARY_PATH': str(tvmlib.parent), 'TEST_DATA_ROOT_PATH': str(work/'tvm-data'),
                       'TVM_CACHE_DIR': str(work/'tvm-cache'), 'TILELANG_CACHE_DIR': str(work/'tilelang-cache'),
                       'TMPDIR': str(work/'tmp')}.items():
        os.environ[key] = value
    (work/'tmp').mkdir(exist_ok=True)
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    read_roots = (root, work, compiler.parent, tvmlib.parent, site)
    blocked, loaded = [], []
    def reject(reason):
        blocked.append(reason)
        raise RuntimeError('offline-only guard: ' + reason)
    def audit(event, values):
        if event in ('subprocess.Popen','os.system','os.fork','os.posix_spawn','socket.connect'):
            reject(event)
        if event == 'import' and values[0].split('.')[0] in ('torch','cupy'):
            reject('runtime import ' + values[0])
        if event == 'ctypes.dlopen' and values[0]:
            path = Path(values[0]).resolve()
            if path not in (compiler, tvmlib):
                reject('non-compiler dlopen')
            loaded.append(str(path))
        if event == 'open' and isinstance(values[0], (str, bytes)):
            path = Path(os.fsdecode(values[0])).resolve()
            if str(path).startswith(('/dev/','/opt/','/home/')) and not any(path.is_relative_to(p) for p in read_roots):
                if str(path) not in ('/dev/null','/dev/urandom'):
                    reject('external project/device/SDK read')
            if isinstance(values[2], int) and values[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT):
                if not path.is_relative_to(work) and str(path) != '/dev/null':
                    reject('external write')
        if event in ('os.mkdir','os.remove','os.rmdir','os.rename','os.link','os.symlink'):
            paths = values[:2] if event in ('os.rename','os.link','os.symlink') else values[:1]
            if any(not Path(os.fsdecode(p)).resolve().is_relative_to(work) for p in paths):
                reject('external filesystem mutation')
    sys.addaudithook(audit)
    import ast
    import ctypes
    import hashlib
    import importlib
    import importlib.machinery
    import types
    sys.path[:0] = [str(root), str(root/'3rdparty/tvm/python'), str(site)]
    source_hashes = {}
    original_get_code = importlib.machinery.SourceFileLoader.get_code
    def source_code(loader, name):
        if name.startswith('tilelang.'):
            path = Path(loader.path).resolve()
            if not path.is_relative_to(root):
                reject('stale compiler Python module')
            source = path.read_bytes()
            source_hashes[name] = {'file': str(path), 'sha256': hashlib.sha256(source).hexdigest()}
            return compile(source, str(path), 'exec', dont_inherit=True)
        return original_get_code(loader, name)
    importlib.machinery.SourceFileLoader.get_code = source_code
    import tvm
    if tvm.support.libinfo()['GIT_COMMIT_HASH'] != 'a8a54d2b1f43c23a47f2fc08779654918eae6464':
        raise RuntimeError('TVM ABI/source revision mismatch')
    def package(name, path):
        module = types.ModuleType(name);module.__path__ = [str(root/path)]
        sys.modules[name] = module
        if '.' in name:
            parent, attr = name.rsplit('.', 1);setattr(sys.modules[parent], attr, module)
        return module
    tl = package('tilelang','tilelang');tl.tvm=tvm;tl._LIB=ctypes.CDLL(str(compiler))
    package('tilelang.engine','tilelang/engine')
    utils=package('tilelang.utils','tilelang/utils')
    utils.deprecated=importlib.import_module('tilelang.utils.deprecated').deprecated
    language_utils=importlib.import_module('tilelang.utils.language')
    for name in ('is_local','is_shared','is_fragment','is_global','is_shared_dynamic','array_reduce'):
        setattr(utils,name,getattr(language_utils,name))
    for name in ('primitives','primitives.gemm','intrinsics'):
        package('tilelang.'+name,'tilelang/'+name.replace('.','/'))
    import tilelang.transform
    import tilelang.language as T
    from dataclasses import dataclass
    from typing import List, Union, Optional
    param=types.ModuleType('tilelang.engine.param');sys.modules[param.__name__]=param
    def reject_dtype(*_):
        reject('runtime parameter conversion')
    param.__dict__.update(dataclass=dataclass,List=List,Union=Union,Optional=Optional,
                          tvm=tvm,torch=types.SimpleNamespace(dtype=str),Buffer=tvm.tir.Buffer,
                          IntImm=tvm.tir.IntImm,Var=tvm.tir.Var,map_torch_type=reject_dtype)
    path=root/'tilelang/engine/param.py';source=path.read_bytes();tree=ast.parse(source,str(path))
    tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ('KernelParam','CompiledArtifact')]
    assert len(tree.body)==2
    exec(compile(tree,str(path),'exec'),param.__dict__)
    from tilelang.engine.lower import lower
    identity={'compiler_library':str(compiler),'compiler_sha256':hashlib.sha256(compiler.read_bytes()).hexdigest(),
              'tvm_file':tvm.__file__,'tvm_library':str(tvmlib),'tvm_sha256':hashlib.sha256(tvmlib.read_bytes()).hexdigest(),
              'parameter_source_sha256':hashlib.sha256(source).hexdigest(),'python_sources':source_hashes,
              'allowed_ctypes_loads':loaded,'blocked_actions':blocked,
              'execution_scope':'IR transformations and C generation only; no SDK build or runtime'}
    return T,tvm,lower,work,identity
