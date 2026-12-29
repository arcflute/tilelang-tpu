# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Bounded scheduling of the final reduction wave and its vector epilogue.

This optional pass operates on SSA before either experimental emitter. It
makes no assumption about asynchronous completion or descriptor release.
"""
from .rv_stream_plan import require


def arrange(graph, wave, ahead=0, *, stagger=False, tail_distance=None):
    """Finish a bounded group of accumulators, with lookahead on input producers.

    Each reduction uses its original predecessor. Shared inputs are visited
    exactly once, even across wave boundaries. Lookahead counts *output tiles*,
    not instructions, and cannot import an accumulator or a store.
    """
    nodes = graph["nodes"]
    order = graph["order"]
    outputs = [i for i in order if nodes[i]["engine"] == "store"]
    require(type(wave) is int and type(ahead) is int and 1 <= wave <= len(outputs)
            and 0 <= ahead <= len(outputs), "wave dimensions")
    require(type(stagger) is bool and (not stagger or wave > 1), 'epilogue distance')
    require(tail_distance is None or (not stagger and type(tail_distance) is int
            and 0 <= tail_distance < wave), 'explicit tail distance')
    lag = (1 if stagger else wave-1) if tail_distance is None else tail_distance
    active = set()
    sequence = []
    seen = set()

    def emit(i, inputs_only=False):
        if i in seen:
            return
        n = nodes[i]
        require(i not in active, "cyclic producer")
        active.add(i)
        for j in n["args"]:
            emit(j, inputs_only)
        active.remove(i)
        if inputs_only and (n["engine"] in ("store", "matrix")
                            or any(j not in seen for j in n["args"])):
            return
        sequence.append(i)
        seen.add(i)

    for i in order:
        if nodes[i]["outer"]:
            emit(i)
    outer_count = len(sequence)
    require(all(nodes[i]["outer"] for i in sequence), "non-invariant load")
    depth = graph["shape"][2]
    operations = [i for i in order if nodes[i]["engine"] == "matrix"]
    final = [i for i in operations if nodes[i]["rect"][5] == depth]
    require([nodes[i]["rect"][:4] for i in final] ==
            [nodes[i]["rect"] for i in outputs], "orphan accumulator")
    for i in operations:
        if nodes[i]["rect"][5] < depth:
            emit(i)
    for start in range(0, len(outputs), wave):
        end = min(start + wave, len(outputs))
        for i in outputs[start:end+ahead]:
            emit(i, inputs_only=True)
        for pos in range(start, end):
            emit(final[pos])
            if pos-start >= lag:
                emit(outputs[pos-lag])
        for i in outputs[max(start, end-lag):end]:
            emit(i)
    require(len(nodes) == len(seen) == len(sequence), "dead or duplicate event")
    graph.update(order=sequence, waves=dict(size=wave, ahead=ahead, invariants=outer_count))
    if stagger:
        graph['waves']['stagger'] = True
    if tail_distance is not None:
        graph['waves']['tail_distance'] = lag
    return graph
