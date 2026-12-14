# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Offline tests of a parent-owned single-use claim. No launch or SDK API.

Enrollment is a separate, trusted operation. A missing ticket is never minted
by the claiming path. This is a crash protocol, not protection against an
account that can replace the code and all durable storage.
"""
import hashlib
import json
import os
from pathlib import Path
import re


class Declined(ValueError):
    pass


def require(ok, reason):
    if not ok:
        raise Declined(reason)


def wire(data):
    return json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def _flush(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def exclusive(path, value):
    # Any partial write permanently blocks the same name, including ENOSPC.
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'wb') as f:
        f.write(wire(value))
        f.flush()
        os.fsync(f.fileno())
    _flush(path.parent)


def _slot(root, key):
    require(type(key) is str and re.fullmatch(r'[a-z0-9-]{8,96}', key), 'identifier')
    root = Path(root)
    require(root.resolve(strict=True) == root and root.stat().st_uid == os.getuid()
            and not root.stat().st_mode & 0o077, 'parent authority')
    return root / fingerprint(key.encode())


def enroll_stub(root, grant):
    """Test fixture provisioning only. Never called during recovery."""
    require(grant['domain'] == 'offline-stub-v1', 'domain')
    slot = _slot(root, grant['id'])
    slot.mkdir(mode=0o700)
    _flush(slot.parent)
    exclusive(slot/'unused', grant)
    return fingerprint(wire(grant))


def validate(grant, trusted, measured, now):
    require(fingerprint(wire(grant)) == trusted, 'not enrolled')
    require(set(grant) == {'id','domain','start','until','binding','limit','calls','admit'}
            and grant['domain'] == 'offline-stub-v1' and grant['admit'] is True, 'no authority')
    require(all(type(i) is int for i in [grant['start'], grant['until'], now])
            and grant['start'] <= now < grant['until'], 'window')
    require(type(grant['calls']) is int and grant['calls'] == 1, 'single use')
    bound = grant['binding']
    require(type(bound) is dict and set(bound) ==
            {'module','runner','source','input','dependencies','target','environment'}
            and all(type(x) is str and re.fullmatch('[0-9a-f]{64}',x) for x in bound.values())
            and wire(measured) == wire(bound), 'identity')
    limits = grant['limit']
    require(type(limits) is dict and set(limits) == {'seconds','bytes','cpu','file','workers'}
            and all(type(x) is int and x > 0 for x in limits.values())
            and limits['workers'] == 1, 'bounds')
    return limits


def claim(root, request, trusted, measured, now):
    """Use only the supervisor's enrollment fingerprint and measured bytes."""
    slot = _slot(root, request['id'])
    require(not (slot.parent/'closed').exists(), 'sealed')
    require(slot.resolve(strict=True) == slot and not (slot/'result').exists(), 'spent')
    path = slot/'unused'
    require(not path.is_symlink() and path.read_bytes() == wire(request), 'ticket')
    limit = validate(request, trusted, measured, now)
    exclusive(slot/'claim', dict(identity=trusted, all=limit, remaining=0, at=now))
    # Both records are durable before the caller may create a worker. Neither
    # an empty receipt nor a lost log is evidence of an unused enrollment.
    path.unlink()
    _flush(slot)
    return slot


def finish(slot, outcome):
    require(not (slot/'unused').exists() and (slot/'claim').is_file(), 'no claim')
    exclusive(slot/'result', dict(state=outcome, remaining=0))


def verify_readback(reply, token, sent, references, guard):
    """Verify an offline transport response against independent parent data."""
    require(type(token) is str and token.strip(), 'missing token')
    require(type(reply) is dict and set(reply) == {'token','ok','return','clean','copies'}
            and reply['token'] == token and reply['ok'] is True
            and type(reply['return']) is int and reply['return'] == 0, 'transport')
    frames = reply['copies']
    require(type(frames) is list and len(frames) == len(sent) == 3, 'buffers')
    require(type(guard) is int and guard > 0 and len(set(map(len, sent))) == 1
            and len(sent[0]) > 2 * guard, 'guard length')
    require(len({g for body in sent for g in (body[:guard], body[-guard:])}) == 6,
            'nonunique guards')
    before = sent[2][guard:-guard]
    require(type(references) is dict and set(references) == {'RNE', 'RTZ', 'RUP', 'RDN'}
            and all(type(v) is bytes and len(v) == len(before) for v in references.values()),
            'incomplete reference set')
    require(all(v[i:i+2] != before[i:i+2] for v in references.values()
                for i in range(0, len(before), 2)), 'ambiguous sentinel')
    for i, (record, initial) in enumerate(zip(frames, sent)):
        require(type(record) is str, 'record')
        body = bytes.fromhex(record)
        require(len(body) == len(initial), 'incomplete')
        require(body[:guard] == initial[:guard] and body[-guard:] == initial[-guard:], 'guard')
        if i < 2:
            require(body == initial, 'input')
    require(reply['clean'] is True, 'cleanup')
    out = body[guard:-guard]
    require(len(out) % 2 == 0 and all(out[i:i+2] != before[i:i+2]
            for i in range(0,len(out),2)), 'unwritten')
    return {key: [i//2 for i in range(0,len(out),2) if out[i:i+2] != ref[i:i+2]]
            for key, ref in references.items()}
