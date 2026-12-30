# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Inspect legal issue choices without loading a target toolchain."""
from argparse import ArgumentParser
from importlib import import_module
import json
from pathlib import Path
import sys
from types import ModuleType


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('op', choices=['gemm', 'w8a16', 'bias_silu'])
    parser.add_argument('--height', type=int, choices=[128, 256, 512], default=256)
    parser.add_argument('--turns', type=int, choices=range(2, 9), default=3)
    parser.add_argument('--beam', type=int, default=12)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--trace', action='store_true')
    args = parser.parse_args()
    pkg = ModuleType('_panel_demo')
    pkg.__path__ = [str(Path(__file__).resolve().parents[3] / 'tilelang' / 'engine')]
    sys.modules[pkg.__name__] = pkg
    gr = import_module(pkg.__name__ + '.rv_stream_granularity')
    ready = import_module(pkg.__name__ + '.rv_stream_ready')
    shape = [2048, args.turns*256, 2048]
    pool = gr.structures(args.op, shape, heights=[args.height], widths=[128], depths=[2048])
    spec = next(s for s in pool if s['options']['groups'] == 2
                and s['options']['cluster'] == [min(1024//args.height, 4), 1])
    graph = gr.graph(args.op, spec)
    # Work units chosen just to exercise the prefix search.
    rates = dict(launch=0, config=1, setup=1, issue=1, wait=1,
                 matrix=1.e-7, vector=1.e-5, load=2.e-5, store=1.e-5)
    profile = dict(schema=1, rates=rates, depth={e: args.depth for e in
                                                ('matrix', 'load', 'store', 'vector')})
    result = ready.propose(graph, [profile], beam=args.beam)
    if not args.trace:
        result.pop('decisions')
        result.pop('events')
        result['proposals'] = [p['options'] for p in result['proposals']]
    print(json.dumps(dict(spec=spec, results=result), sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
