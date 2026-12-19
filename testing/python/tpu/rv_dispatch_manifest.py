# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Pure checks for an offline handoff. No dispatch or default endpoint."""
import json
import re


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _sha(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _wire(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)


def select(manifest, order, variant_id, digest, predecessor, expected):
    """Select by exact identity. The trusted order and closed receipt are independent inputs."""
    _require(type(order) is tuple and order and all(type(v) is str and v for v in order)
             and len(set(order)) == len(order), 'bad reference order')
    _require(type(manifest) is list and all(type(item) is dict for item in manifest)
             and tuple(item.get('variant_id') for item in manifest) == order, 'manifest order')
    _require(type(variant_id) is str and variant_id in order and _sha(digest), 'requested variant')
    for item in manifest:
        _require(set(item) == {'variant_id', 'sha256', 'limit'} and _sha(item['sha256'])
                 and type(item['limit']) is int and item['limit'] == 1, 'invalid member')
    record = next(item for item in manifest if item['variant_id'] == variant_id)
    _require(record['sha256'] == digest, 'module mismatch')
    _require(type(expected) is dict and set(expected) == {'member', 'closed', 'prior', 'debit', 'receipt'}
             and type(expected['member']) is str and expected['member'] and expected['closed'] is True
             and all(_sha(expected[k]) for k in ('prior', 'debit', 'receipt')), 'missing predecessor')
    _require(type(predecessor) is dict and _wire(predecessor) == _wire(expected), 'unbound predecessor')
    return dict(record)
