# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Explicit local storage, tensor descriptor and DMA descriptor choices.

Choices address the verified register *classes*, never arbitrary register
numbers. The period starts over at the next M epoch, after the final drain.
Only the full reduction, one-weight-per-column experiment can use this ABI.
"""
from itertools import product

from .rv_stream_plan import require


def direct_geometry(h, w, k, *, granularity=None):
    """Shape fields of the opt-in full reduction NT and its joined store."""
    if granularity is not None:
        return (type(granularity) is int and granularity == 1
                and all(type(v) is int for v in (h, w, k))
                and h in (64, 128, 256, 512) and w in (128, 256, 512) and k == 2048)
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
    require(all(e['issue'] == p for p, e in enumerate(events)), 'issue sequence')
    users = [[] for _ in events]
    for event in events:
        for src in event['inputs']:
            require(0 <= src < event['issue'], 'future producer')
            users[src].append(event['issue'])
    weights = [e for e in events if e['kind'] == 'weight']
    if plan['cache'] == 'reload':
        return _replicas(plan, events, weights, users, sizes)
    active = sorted((addr[k], sizes[k]) for k in addr if k.startswith('W'))
    require(len(active) == 1 + (spec['local'] == 1), 'weight allocation count')
    # A larger M can tie the weight extent. Preserve declaration order
    # for equal sizes in the packed replay. Never assume W starts at zero.
    packed = sorted((k for k in sizes if '_v' not in k), key=lambda k: -sizes[k])
    first = 'W'+str(plan['n_pipeline']['weight'])
    origin = sum(sizes[k] for k in packed[:packed.index(first)])
    if spec['local'] == 2:
        hole = (origin, origin+sizes[first])
        require(plan.get('vacant') == list(hole) and
                all(y <= hole[0] or hole[1] <= x for x, y, _ in ranges)
                and addr[first] == sum(sizes.values())
                and sum(active[0]) == plan['tail'], 'fixed high vacancy')
    else:
        require(addr[first] == origin and 'vacant' not in plan, 'base weight location')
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
        wanted = 'W'+str(plan['n_pipeline']['weight'])
        if spec['local'] == 1 and j % 2:
            wanted += '_v1'
        require(e['slot'] == wanted, 'weight version')
        g, t = e['descriptors']
        require(g[0] == 33+2*choice(spec['gr'], j)
                and t[0] == (low, high)[choice(spec['tr'], j)] < 31, 'weight register')
        reads = e['consumers']
        require(users[pos] == reads, 'missing or extra consumer')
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


def interference(events):
    """Closed intervals per W, starting at its definition in the issue IR.

    Use the drain covering the last matrix reader for all three classes.
    A descriptor's last explicit use may precede that drain. This conservative
    envelope only handles stores with adjacent explicit waits.
    """
    occupied, conflicts = [], []
    for node in events:
        if node['kind'] != 'weight':
            continue
        start = node['issue']
        last = max(node['consumers'])
        end = node['release_boundary']
        require(start < last <= end < len(events) and events[end]['drain']
                and not any(e['drain'] for e in events[last:end]), 'weight drain')
        occupied = [(i, e) for i, e in occupied if e >= start]
        conflicts.extend((i, start) for i, _ in occupied)
        occupied.append((start, end))
    return conflicts


def colorable(events, spec):
    """Check each pool separately, including edge cases at epoch rollover."""
    return all(choice(spec[k], events[i]['iteration']) !=
               choice(spec[k], events[j]['iteration'])
               for i, j in interference(events) for k in ('local', 'tr', 'gr'))


def _replicas(plan, events, weights, users, sizes):
    """Verify disjoint destinations, a shared GR and the drain before reissue."""
    a, width = plan['cluster'][0], plan['loops'][1]
    cells = [n for n in plan['nodes'] if n['kind'] == 'weight']
    keys = ['W'+str(n['id']) for n in cells]
    require(plan['binding'] == dict(local=0, tr=0, gr=0) and
            len(keys) == a == plan['output_leases']['merge'] and
            set(keys) == {k for k in sizes if k.startswith('W')} and
            len(weights) == a*width*plan['loops'][0], 'reload population')
    history, previous = [], {}
    for seq, e in enumerate(weights):
        turn, m = divmod(seq, a)
        i = e['issue']
        g, t = e['descriptors']
        require((e['epoch'], e['iteration']) == divmod(turn, width) and
                e['slot'] == keys[m] and e['generation'] == turn and
                t == [8+a if not m else 8+3*a+m, turn+1] and
                t[0] < 31 and g == [33, turn+1], 'replica binding')
        start = i-m
        require(weights[turn*a]['issue'] == start and
                e['rect'] == weights[turn*a]['rect'] and
                e['consumers'] == users[i] == [start+a+m], 'replica mapping')
        r = start+a+m
        dest = events[r]
        end = dest['completion_boundary']
        require(dest['kind'] == 'overwrite_nt' and dest['inputs'][1] == i
                and dest['descriptors'][1] == t and e['last_reader'] == r
                and e['descriptor_last'] == [start+a-1, r]
                and end == e['release_boundary'] and events[end]['drain'],
                'replica last reader')
        lo = plan['addresses'][e['slot']]
        resources = {}
        for pool, item in [('local', (lo, lo+sizes[e['slot']])), ('tr', t[0]), ('gr', g[0])]:
            first = start if pool == 'gr' else i
            prev = previous.get((pool, item))
            if prev and prev['definition'] == first:
                require(pool == 'gr' and prev['generation'] == turn+1, 'duplicate definition')
                resources[pool] = prev
                continue
            if prev:
                require(prev['release'] <= e['wait_before'] < first, 'live replica')
                prev['next_definition'] = first
            last = start+a-1 if pool == 'gr' else r
            resources[pool] = previous[pool, item] = dict(
                identity=item, generation=turn+1, definition=first, last_issue=last,
                release=end, previous=prev['definition'] if prev else None, next_definition=None)
        history.append(dict(rank=e['rank'], epoch=e['epoch'], column=e['iteration'],
                            region=e['rect'], producer=i, consumers=[r], first_read=r,
                            wait_before=e['wait_before'], resources=resources))
    return history
