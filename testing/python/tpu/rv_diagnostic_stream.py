# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""One ordered diagnostic stream. The parent supplies a separately pinned profile."""
from hashlib import sha256
import re

from rv_once import require


_ADDRESS = rb'0x[1-7][0-9a-f]{11}'
_ERROR = re.compile(rb'\b(failed|failure|error|fatal|panic|timeout)\b', re.I)


def profile(lines):
    """Freeze all bytes except two addresses and the repeated zone address."""
    require(type(lines) is tuple and len(lines) == 13, 'profile coverage')
    require(all(type(x) is bytes and x and x.isascii() and not _ERROR.search(x)
                and not any(b < 32 for b in x) for x in lines), 'profile content')
    patterns = []
    for i, line in enumerate(lines):
        pieces = re.split(_ADDRESS, line) if i in (10, 11) else [line]
        require(len(pieces) == {10: 3, 11: 2}.get(i, 1), 'address fields')
        patterns.append(re.compile((b'(' + _ADDRESS + b')').join(map(re.escape, pieces))))
    return tuple(patterns)


class Stream:
    """A split line never counts as a successful check. Any error is sticky."""

    def __init__(self, rules, fence):
        require(len(rules) == 13 and re.fullmatch(rb'[0-9a-f]{48}', fence), 'profile or fence')
        self.rules = rules
        self.fence = b'@ready ' + fence
        self.seen = self.released = self.closed = False
        self.pending = b''
        self.count = self.lines = 0
        self.faults = []
        self.hash = sha256()

    def _fail(self, reason):
        self.faults.append((self.lines, reason, self.released))

    def feed(self, data):
        require(type(data) is bytes and not self.closed, 'closed diagnostic stream')
        self.count += len(data)
        self.hash.update(data)
        if self.count > 65536:
            self._fail('overflow')
            return
        self.pending += data
        while b'\n' in self.pending:
            line, self.pending = self.pending.split(b'\n', 1)
            if line == self.fence:
                if self.seen or self.lines != len(self.rules):
                    self._fail('misplaced fence')
                self.seen = True
                continue
            self.lines += 1
            match = self.rules[self.lines-1].fullmatch(line) if self.lines <= len(self.rules) else None
            if not match or _ERROR.search(line):
                self._fail('unexpected line')
            elif self.lines == 11:
                base, self.zone = (int(x, 16) for x in match.groups())
                if self.zone != base + 0x40000000:
                    self._fail('zone offset')
            elif self.lines == 12 and int(match[1], 16) != getattr(self, 'zone', None):
                self._fail('different zone')

    def release(self):
        if (not self.seen or self.closed or self.pending or self.released
                or self.lines != len(self.rules)):
            self._fail('incomplete or repeated boundary')
        require(not self.faults, 'launch veto')
        self.released = True

    def finish(self, *, eof, io_ok, truncated):
        require(not self.closed, 'duplicate terminal')
        self.closed = True
        if eof is not True or io_ok is not True or truncated is not False or self.pending:
            self._fail('incomplete stream')
        if self.lines != len(self.rules):
            self._fail('line count')
        return dict(bytes=self.count, digest=self.hash.hexdigest(), diagnostics=self.lines,
                    faults=self.faults, fence=self.seen, released=self.released)


def replay(rules, token, raw, receipt):
    """Replay an accepted raw capture using the independent ingress receipt."""
    s = Stream(rules, token)
    require(type(raw) is bytes and raw.count(s.fence+b'\n') == 1, 'fence count')
    cut = raw.index(s.fence+b'\n') + len(s.fence)+1
    s.feed(raw[:cut])
    s.release()
    s.feed(raw[cut:])
    summary = s.finish(eof=receipt['eof'], io_ok=receipt['io_ok'], truncated=receipt['truncated'])
    require(not summary['faults'] and type(receipt['count']) is int
            and receipt['count'] == summary['bytes'] and receipt['digest'] == summary['digest']
            and receipt['diagnostics'] == summary['diagnostics'], 'incomplete ingress')
    return summary
