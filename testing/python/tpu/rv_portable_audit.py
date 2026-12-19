# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Cross-check a redacted process log and the links of a static test unit.

The caller supplies the creation and observation witness independently of
the portable report. The linked-site table never defines its own coverage.
"""


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _uint(value):
    return type(value) is int and value >= 0


def check_tree(tree, witness, *, success=True):
    """Check a main process, private init and one worker, including a forced stop."""
    rc = tree['return_code']
    _need(_uint(rc) and (rc == 0) is success and tree['tree_empty'] is True,
          'service exit')
    parents = {}
    identities = {}
    private = {}
    for item in witness['created']:
        label = item['label']
        _need(type(label) is str and label and label not in identities
              and type(item['identity']) is str and item['identity']
              and item['identity'] not in identities.values(), 'creation identity')
        pid = item['private']
        _need(type(pid) is list and len(pid) <= 1 and all(map(_uint, pid)), 'private pid')
        identities[label] = item['identity']
        parents[label] = item['parent']
        private[label] = pid
    _need(sorted(private.values()) == [[], [1], [2]], 'private init and worker')
    main, init, worker = sorted(private, key=private.get)
    _need(parents == {main: None, init: main, worker: init}, 'tree ancestry')
    _need(identities == witness['observed'] and
          sorted(identities.values()) == sorted(witness['exited']), 'observed process exit')
    names = sorted(identities)
    _need(sorted(p['label'] for p in tree['pids']) == names, 'unique process labels')
    for item in tree['pids']:
        name = item['label']
        _need(item['main'] is (main == name) and item['parent'] == parents[name]
              and item['identity'] == identities[name] and item['private'] == private[name]
              and all(map(_uint, item['private'])) and item['pidfd'] is True, 'pidfd identity')
    _need(sorted(tree['exited']) == names, 'missing pidfd exit')
    _need(tree['samples'] and len(tree['samples']) == len(witness['samples']), 'sample count')
    width = tree['affinity_width']
    _need(_uint(width) and 0 < width <= 2, 'affinity')
    for row, observed in zip(tree['samples'], witness['samples']):
        _need(sorted(row['pids']) == sorted(observed) and len(set(observed)) == len(observed)
              and set(observed) <= set(names), 'sample membership')
        _need(all(_uint(row[k]) for k in ('memory', 'tasks', 'shmem'))
              and row['memory'] <= 6 << 30 and row['tasks'] <= 128
              and row['shmem'] < 512 << 20, 'resource sample')
        for mask in row['masks']:
            _need(mask and all(_uint(i) and i < width for i in mask)
                  and len(set(mask)) == len(mask), 'affinity sample')
    return names


def check_sites(projection, linked):
    """Map every source call and tail jump to one linked instruction.

    The separate registration check covers the constructor in .text.startup.
    """
    functions = ('example', 'main_kernel', 'main_kernel_wrapper')
    _need(projection['object'] == linked['object'] and set(linked['entries']) == set(functions),
          'linked identity')
    expected = {}
    ranges = []
    for fn in functions:
        start, length = projection['funcs'][fn]
        row = linked['entries'][fn]
        _need(all(_uint(v) for v in (start, length, row['origin'], row['base'], row['length']))
              and length and [row['origin'], row['length']] == [start, length], 'function extent')
        base = row['base']
        for a, b, n in ranges:
            _need((a + n <= start or start + length <= a)
                  and (b + n <= base or base + length <= b), 'overlapping functions')
        ranges.append((start, base, length))
        cursor = start
        for pc, size, op, _, target in projection['code'][fn]:
            _need(_uint(pc) and pc == cursor and _uint(size) and 1 <= size <= 15, 'instruction extent')
            cursor += size
            if op in ('call', 'jmp'):
                _need(size == 5 and type(target) is str and target, 'unresolved transfer')
                expected[pc] = (base + pc - start, target)
        _need(cursor == start + length, 'incomplete interval')
    resolved, table = {}, {}
    for site in linked['sites']:
        pc, address, target = site['obj'], site['linked'], site['target']
        _need(_uint(pc) and _uint(address) and pc not in resolved
              and expected.get(pc) == (address, target), 'duplicate or misplaced link')
        pair = (site['plt'], site['got'])
        _need(all(_uint(v) and v for v in pair) and table.setdefault(target, pair) == pair,
              'inconsistent PLT or GOT')
        resolved[pc] = (address, target)
    _need(resolved == expected and all(len({p[i] for p in table.values()}) == len(table)
                                       for i in (0, 1)), 'incomplete or aliased links')
    return sorted(expected)
