# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Separate a numerical observation from a complete, anomaly-free run prefix."""
import re

from rv_once import require


def review_exit(record, stderr, expected_lines=()):
    """Check both channels before crediting a completed case.

    Expected diagnostics must be explicitly reviewed in advance. A matching
    numerical result alone says nothing about a truncated diagnostic stream.
    No decision here supplies runtime permission.
    """
    require(type(record) is dict and set(record) == {
        'status', 'complete', 'tree_empty', 'stderr_bytes', 'numeric_match'
    }, 'terminal evidence')
    require(type(record['status']) is int and record['status'] == 0, 'process status')
    require(record['complete'] is True and record['tree_empty'] is True, 'incomplete cleanup')
    require(type(stderr) is bytes and type(record['stderr_bytes']) is int
            and record['stderr_bytes'] == len(stderr), 'missing diagnostics')
    require(type(expected_lines) is tuple and all(type(x) is bytes and x for x in expected_lines),
            'diagnostic policy')
    lines = stderr.splitlines()
    require(not stderr or stderr.endswith(b'\n'), 'truncated diagnostics')
    for i, line in enumerate(lines):
        require(not re.search(rb'\b(failed|failure|fatal|error|panic|timeout)\b', line, re.I),
                'reported failure at line '+str(i+1))
    require(all(line in expected_lines for line in lines), 'unclassified diagnostics')
    require(record['numeric_match'] is True, 'numerical mismatch')
