# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Run a finite issue-window search using only the Python standard library."""
from argparse import ArgumentParser
from importlib import import_module
import json
from pathlib import Path
import sys
from types import ModuleType


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument('--depth', type=int, default=2)
    args.add_argument('--fraction', type=float, default=1.0)
    args.add_argument('--beam', type=int, default=12)
    args.add_argument('--trace', action='store_true')
    ns = args.parse_args()
    pkg = ModuleType('_queue_demo')
    pkg.__path__ = [str(Path(__file__).resolve().parents[3] / 'tilelang' / 'engine')]
    sys.modules[pkg.__name__] = pkg
    model = import_module(pkg.__name__ + '.rv_stream_queue')
    graph = model.position_window(8, 10, 60)
    profile = dict(schema=1, rates=dict(issue=1, launch=0), depth=dict(load=ns.depth),
                   fractions={'matrix+load': ns.fraction, 'load+matrix': ns.fraction})
    report = model.schedule(graph, [profile], beam=ns.beam)
    if not ns.trace:
        report = dict(matrix_positions=[o.index(8) for o in report['orders']],
                      order=report['orders'][0], units='abstract ticks',
                      prediction_only=True)
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
