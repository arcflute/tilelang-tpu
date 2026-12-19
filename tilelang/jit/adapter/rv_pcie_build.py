# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""PCIe device argv only. No process creation, host discovery or runtime import."""
import os
from pathlib import Path


def device_commands(gcc, layout, directory, definitions, includes, *, keep_evidence=False):
    """Keep the adapter and the isolated build on identical device inputs."""
    src = os.fspath(directory)
    kernel = os.path.join(src, 'kernel.o')
    helper = os.path.join(src, 'ppl_helper.o')
    library = os.path.join(src, 'libkernel.so')
    lto = '-flto=1' if keep_evidence else '-flto'
    common = [gcc, *definitions, '-Dlibkernel_EXPORTS', *includes, '-O3', '-DNDEBUG', '-fPIC', lto]
    compile_steps = []
    for source, output in ((os.path.join(src, 'kernel.c'), kernel),
                           (str(layout.ppl_helper_source), helper)):
        dep = ['-MD', '-MF', output + '.d'] if keep_evidence else []
        compile_steps.append([*common, *dep, '-c', source, '-o', output])
    link = [gcc, '-shared', '-fPIC', lto, '-Wl,--no-undefined', '-Wl,-soname,libkernel.so',
            '-o', library, kernel, helper, '-Wl,--whole-archive', str(layout.firmware_archive),
            '-Wl,--no-whole-archive', '-Wl,-s', '-ldl', '-lm']
    if keep_evidence:
        link.extend(['-save-temps=obj', '-v', '-Wl,-t,-t', '-Xlinker', '-Map',
                     '-Xlinker', os.path.join(src, 'link.map')])
    return [*compile_steps, link]


def offline_commands(layout, directory):
    """Plan a fresh pair build without constructing a host adapter.

    Source and assignment verification belong to the caller. This function
    constructs argv and confers no authority to use an artifact.
    """
    if layout.chip != 'bm1690e' or layout.arch != 'tpub_7_1_e':
        raise ValueError('PCIe RV pair requires bm1690e')
    layout.require_base()
    layout.require_rvt_api()
    dirs = layout.include_dirs + (layout.host_include, layout.runtime_include)
    if not all(p.is_dir() for p in dirs) or not layout.firmware_archive.is_file():
        raise FileNotFoundError('incomplete PCIe RV build dependencies')
    gcc = str(layout.pcie_cross_gcc())
    definitions = ['-D' + d for d in layout.compile_definitions]
    definitions += ['-DTILELANG_TPU_RV', '-DTILELANG_RV_PCIE_PAIR_V1']
    root = Path(directory)
    if root.resolve() != root or not root.is_dir() or any(root.iterdir()):
        raise ValueError('expected an empty physical build directory')
    return device_commands(gcc, layout, root, definitions, ['-I' + str(p) for p in dirs],
                           keep_evidence=True)
