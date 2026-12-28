# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Explicit local storage, tensor descriptor and DMA descriptor choices.

Choices address the verified register *classes*, never arbitrary register
numbers. The period starts over at the next M epoch, after the final drain.
Only the full reduction, one-weight-per-column experiment can use this ABI.
"""
from itertools import product

from .rv_stream_plan import require


def direct_geometry(h, w, k):
    """Shape fields of the opt-in full reduction NT and its joined store."""
    return (h in (128, 256) and w in (256, 512) and k == 2048
            and h % 64 == w % 64 == 0 and 4*h <= 1024)


def choice(mode, iteration):
    return iteration % 2 if mode == 1 else mode // 2


def validate(spec, pipeline):
    require(isinstance(spec, dict) and set(spec) == {'local', 'tr', 'gr'}
            and all(type(x) is int and x in (0, 1, 2) for x in spec.values()),
            'unknown resource selection')
    require(pipeline and pipeline['versions'] == 1 + (spec['local'] == 1),
            'physical weight count')
    require(pipeline['after_nt'] is None or all(x == 1 for x in spec.values()),
            'prefetch must alternate every weight resource')


def candidates(window, available=(2, 2, 2), *, controls=False):
    """Color the weight intervals independently for storage, TR and GR.

    In a drained schedule the intervals form an independent set. With
    distance one the overlap graph is a path. A second check after native
    replay validates the actual intervals, including the epoch transition.
    """
    require(len(available) == 3 and all(type(n) is int and n in (1, 2)
                                       for n in available), 'resource budget')
    for modes in product(*(range(3 if controls and n == 2 else n) for n in available)):
        if window is None or modes == (1, 1, 1):
            yield dict(zip(('local', 'tr', 'gr'), modes))


def trace(plan, events):
    """Verify the W allocation and return resource histories for one rank.

    RAW links follow the data operands. WAR and WAW links terminate at
    conservative store drains, even when only a descriptor is reused.
    The recorded boundaries are requirements of the experimental path.
    """
    spec = plan['binding']
    validate(spec, plan['n_pipeline'])
    sizes = {b['name']: b['size'] for b in plan['problem']['buffers']}
    addr = plan['addresses']
    require(sizes.keys() == addr.keys(), 'storage set')
    ranges = sorted((x, x+sizes[key], key) for key, x in addr.items())
    require(all(0 <= x < y <= plan['problem']['capacity']
                and x % plan['problem']['alignment'] == 0 for x, y, _ in ranges)
            and all(y <= z for (_, y, _), (z, _, _) in zip(ranges, ranges[1:])),
            'storage overlap')
    weights = [e for e in events if e['kind'] == 'weight']
    a = plan['cluster'][0]
    merge = plan['output_leases']['merge']
    low = 8+a
    high = low+1+merge+a
    seen, history = {}, []
    require(len(weights) == plan['loops'][0]*plan['loops'][1], 'weight count')
    for seq, e in enumerate(weights):
        j = e['iteration']
        pos = e['issue']
        require(divmod(seq, plan['loops'][1]) == (e['epoch'], j), 'weight order')
        g, t = e['descriptors']
        require(g[0] == 33+2*choice(spec['gr'], j)
                and t[0] == (low, high)[choice(spec['tr'], j)] < 31, 'weight register')
        reads = e['consumers']
        require(len(set(reads)) == len(reads) == a and all(
            events[r]['inputs'][1] == pos and events[r]['descriptors'][1] == t
            and events[r]['kind'] == 'overwrite_nt'
            and (events[r]['iteration'], events[r]['epoch']) == (j, e['epoch'])
            for r in reads), 'consumer set')
        release = events[max(reads)]['completion_boundary']
        require(e['last_reader'] == max(reads) and e['release_boundary'] == release
                and e['descriptor_last'] == [pos, max(reads)], 'last reference')
        start = addr[e['slot']]
        span = (start, start+sizes[e['slot']])
        links = {}
        for resource, identity, gen in (('local', span, e['generation']+1),
                                         ('tr', *t), ('gr', *g)):
            key = (resource, identity)
            old = seen.get(key)
            require(gen == (old['generation']+1 if old else 1), 'resource generation')
            if old:
                require(old['release'] <= e['wait_before'] < pos, 'unreleased W resource')
                old['next_definition'] = pos
            last = pos if resource == 'gr' else max(reads)
            seen[key] = links[resource] = dict(identity=identity, generation=gen,
                definition=pos, last_issue=last, release=release,
                previous=old['definition'] if old else None, next_definition=None)
        history.append(dict(rank=e['rank'], epoch=e['epoch'], column=j, region=e['rect'],
                            producer=pos, consumers=reads, first_read=min(reads),
                            wait_before=e['wait_before'], resources=links))
    return history
