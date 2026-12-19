# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Offline selection using closed, paired tuning requests. No device access."""
from statistics import median


def rank(manifest, blocks, *, width=None):
    """Rank an entire tuning round. Never pick a fastest individual request.

    The independent receipt consumer supplies identities from the build
    catalog. A module cannot silently switch roles between blocks.
    """
    if len(blocks) < 2 or not manifest:
        raise ValueError('missing comparisons')
    if len({x['sha256'] for x in manifest.values()}) != len(manifest):
        raise ValueError('relabelled image')
    times = {k: [] for k in manifest}
    sessions, cohort, requests = set(), set(), set()
    for ordinal, block in enumerate(blocks, 1):
        if len(block) != len(times) or {x['label'] for x in block} != set(times):
            raise ValueError('incomplete block')
        for row in block:
            name = row['label']
            image = manifest[name]
            elapsed = row['elapsed_ns']
            ticks = row['clock_ns']
            if (type(row['block']) is not int or row['block'] != ordinal
                    or not row['request_id'] or row['request_id'] in requests
                    or not row['session'] or row['op'] != image['op']
                    or len(ticks) != 4 or not all(type(t) is int for t in ticks)
                    or not (0 < ticks[0] <= ticks[1] <= ticks[2])
                    or elapsed != ticks[2] - ticks[0] or not 0 < ticks[3] < elapsed):
                raise ValueError('invalid block, request identity or raw timing')
            requests.add(row['request_id'])
            if (type(elapsed) is not int or elapsed < 1 or row['phase'] != 'score'
                    or row['session'] in sessions or row['module_sha256'] != image['sha256']
                    or row['variant'] != image['variant'] or row['entry'] != image['entry']
                    or row['tile_w'] != image['width'] or row['view'] != image['cols']):
                raise ValueError('inconsistent tuning receipt')
            cohort.add(tuple(row[k] for k in ('experiment', 'bdf', 'host_sha256', 'clock',
                                              'op', 'cores', 'ab_sha256', 'ref_sha256',
                                              'runtime_sha256', 'domain')))
            sessions.add(row['session'])
            times[name].append(elapsed)
    if len(cohort) != 1:
        raise ValueError('mixed cohorts')
    return sorted((median(t), k) for k, t in times.items()
                  if width is None or (manifest[k]['width'] == width and
                                       manifest[k]['cols'] == manifest[k]['width']*4))
