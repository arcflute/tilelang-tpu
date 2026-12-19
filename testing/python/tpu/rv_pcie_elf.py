# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Bounded ELF reader for this RV device build profile. Never loads the image."""
from hashlib import sha256
from struct import iter_unpack, unpack_from


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def span(blob, start, size):
    require(0 <= start <= start + size <= len(blob), 'file bounds')
    return blob[start:start+size]


def string(data, pos):
    require(0 <= pos < len(data), 'string offset')
    return data[pos:data.index(b'\0', pos)].decode('ascii')


ENTRY = ('example', 'main_kernel', 'main_kernel_wrapper', 'tpu_kernel_register_main_kernel')


class Image:
    """Require a complete section table, even for the stripped shared object."""

    def __init__(self, blob, *, linked):
        self.blob = blob
        self.digest = sha256(blob).hexdigest()
        require(span(blob, 0, 7) == b'\x7fELF\x02\x01\x01', 'ELF64 LE')
        header = unpack_from('<HHIQQQIHHHHHH', span(blob, 0, 64), 16)
        kind, isa, version, entry, p, s, flags, hs, ps, np, ss, ns, strings = header
        require((kind, isa, version, entry, flags, hs, ss) ==
                (3 if linked else 1, 243, 1, entry if linked else 0, 5, 64, 64), 'RV64GC LP64D')
        require(0 < strings < ns and s >= hs and s % 8 == 0, 'sections')
        rows = list(iter_unpack('<IIQQQQIIQQ', span(blob, s, ss*ns)))
        require(not any(rows[0]) and rows[strings][1] == 3, 'shstrtab')
        names = span(blob, *rows[strings][4:6])
        self.sections = {}
        self.loads = []
        self.relocations = {}
        dynamic = []
        if linked:
            require(ps == 56 and p >= hs and np > 0, 'program table')
            for t, f, off, va, _, files, mem, align in iter_unpack('<IIQQQQQQ', span(blob, p, ps*np)):
                span(blob, off, files)
                require(files <= mem and not (align & (align-1))
                        and (align < 2 or (va-off) % align == 0), 'segment')
                if t == 1:
                    require(f in (4, 5, 6) and all(va >= a+n for a, _, _, n, _ in self.loads),
                            'load permissions or overlap')
                    self.loads.append((va, off, files, mem, f))
                if t == 2:
                    dynamic.append((va, off, files))
        else:
            require(not (p or np or ps), 'unexpected segment')
        for index, row in enumerate(rows):
            ni, t, f, va, off, size, link, info, align, stride = row
            name = string(names, ni)
            require(name not in self.sections and link < ns and not (align & (align-1))
                    and (not stride or size % stride == 0), 'invalid section')
            if t != 8:
                span(blob, off, size)
            if linked and f & 2:
                owner = [seg for seg in self.loads if seg[0] <= va and va+size <= seg[0]+seg[3]]
                require(len(owner) == 1, 'unmapped section')
                a, b, length, _, perms = owner[0]
                require((not (f & 1) or perms & 2) and (not (f & 4) or perms & 1)
                        and (t == 8 or (va-a == off-b and va+size <= a+length)), 'section map')
            self.sections[name] = row
        self.by_index = list(self.sections)
        require('.text' in self.sections and '.riscv.attributes' in self.sections, 'RV sections')
        if not linked:
            require(self.sections['.text'][5] == 0 and '.gnu.lto_.opts' in self.sections,
                    'expected slim LTO')
            return
        require('.dynamic' in self.sections and dynamic == [self.sections['.dynamic'][3:6]],
                'dynamic mapping')
        sym = self.sections['.dynsym']
        require(sym[1] == 11 and sym[9] == 24 and self.by_index[sym[6]] == '.dynstr', 'symbols')
        self.symbols = []
        self.functions = {}
        table = self.data('.dynstr')
        for n, info, other, ix, addr, size in iter_unpack('<IBBHQQ', self.data('.dynsym')):
            name = string(table, n)
            self.symbols.append(name)
            if name in ENTRY:
                require(info == 18 and other == 0 and ix < ns and self.by_index[ix] == '.text'
                        and size > 0 and name not in self.functions and addr % 2 == 0
                        and rows[ix][3] <= addr < addr+size <= rows[ix][3]+rows[ix][5],
                        'export ' + name)
                self.functions[name] = (addr, size)
        require(set(ENTRY) == self.functions.keys(), 'missing export')
        require(entry == self.functions[ENTRY[-1]][0], 'registration entry')
        for key in ('.rela.dyn', '.rela.plt'):
            r = self.sections[key]
            require(r[1] == 4 and self.by_index[r[6]] == '.dynsym' and r[9] == 24, 'rela')
            for at, code, addend in iter_unpack('<QQq', self.data(key)):
                i, typ = divmod(code, 2**32)
                require(i < len(self.symbols) and at not in self.relocations
                        and typ in ((5,) if key == '.rela.plt' else (2, 3))
                        and (typ == 3) == (i == 0)
                        and any(a <= at <= a+mem-8 and f & 2 for a, _, _, mem, f in self.loads),
                        'invalid relocation')
                self.relocations[at] = (typ, self.symbols[i], addend)
        tags = {}
        for t, v in iter_unpack('<QQ', self.data('.dynamic')):
            if not t:
                break
            tags.setdefault(t, []).append(v)
        else:
            raise ValueError('unterminated dynamic')
        for key, tag, length in (('.init_array', 25, 27), ('.rela.dyn', 7, 8),
                                 ('.rela.plt', 23, 2), ('.dynstr', 5, 10), ('.dynsym', 6, None)):
            section = self.sections[key]
            total = section[5]
            if key == '.rela.dyn':
                plt = self.sections['.rela.plt']
                require(section[3] + total == plt[3], 'rela adjacency')
                total += plt[5]
            require(tags.get(tag) == [section[3]] and
                    (not length or tags.get(length) == [total]), 'dynamic ' + key)
        self.needed = [string(table, i) for i in tags.get(1, [])]
        require(self.needed == ['libdl.so.2', 'libm.so.6', 'libc.so.6']
                and [string(table, i) for i in tags.get(14, [])] == ['libkernel.so']
                and not {15, 22, 29}.intersection(tags), 'dynamic dependency')
        base, _, size = self.sections['.init_array'][3:6]
        found = [pos for pos in range(base, base+size, 8)
                 if self.relocations.get(pos) == (2, ENTRY[-1], 0)]
        require(len(found) == 1, 'constructor registration')
        self.registration = found[0]

    def data(self, key):
        require(key in self.sections and self.sections[key][1] != 8, 'missing ' + key)
        return span(self.blob, *self.sections[key][4:6])

    def at(self, address, size):
        for va, offset, length, _, _ in self.loads:
            if va <= address and address+size <= va+length:
                return span(self.blob, offset+address-va, size)
        raise ValueError('unbacked address')

    def kernel(self, variant):
        require(variant in ('S_desc', 'G_late'), 'variant')
        if not self.loads:
            for key in (*ENTRY, 'rv_pair_purpose'):
                matches = [s for s in self.sections if s.startswith('.gnu.lto_' + key + '.')]
                require(len(matches) == 1 and self.data(matches[0]), 'LTO definition')
            return  # Variant attribution needs the companion build record.
        key = '.tilelang.rv.pcie'
        require(self.data(key) == ('rv-pcie-pair-v1:' + variant).encode() + b'\0'
                and self.sections[key][1:3] == (1, 2), 'device purpose')
