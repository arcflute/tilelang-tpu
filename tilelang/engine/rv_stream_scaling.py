# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Offline counterfactuals for validated panel schedules. No dispatch interface."""

from collections import Counter
from math import dist, isfinite, log1p, prod

from .rv_stream_panels import expand
from .rv_stream_plan import require


def waves(plan, rank):
    """Project grouped stores without inventing data dependencies for estimates."""
    lease = plan.get("output_leases")
    if not lease:
        yield from expand(plan, rank)
        return
    issue = lease["issues"]
    groups = {b["logical"][0]: b for b in lease["bundles"]}
    graph = dict(plan, order=issue)
    stream = list(expand(graph, rank))
    index = {(e["loop"], e["id"]): e["issue"] for e in stream}
    for e in stream:
        if e["engine"] == "store":
            b = groups[e["id"]]
            x, _, y, z = e["rect"]
            e = dict(e, rect=[x, x + b["height"], y, z],
                     deps=[index[e["loop"], k] for k in b["sources"]])
        yield e


def estimate(plan, rank, rates, *, share_dma=False, share_math=False):
    """One relative service scenario. Never used to justify a memory lifetime."""
    units = ("load", "store", "vector", "matrix", "issue", "fence", "turn")
    require(all(isfinite(rates[k]) and rates[k] >= 0 for k in units), "rates")
    end, issue, last, fences = [], 0, None, 0
    demand, available, traffic = Counter(), Counter(), Counter()
    for e in waves(plan, rank):
        kind = e["engine"]
        rect = e["rect"]
        require(all(0 <= j < len(end) for j in e["deps"]), "early")
        ready = max((end[j] for j in e["deps"]), default=0)
        if kind == "view":
            end.append(ready)
            continue
        require(kind in units[:4], "resource")
        unit = kind
        dimensions = [b-a for a, b in zip(rect[::2], rect[1::2])]
        require(dimensions and min(dimensions) > 0, "extent")
        count = prod(dimensions[:3] if kind == "matrix" else dimensions[:2])
        if kind in ("load", "store"):
            unit = "dma" if share_dma else kind
            count *= 1 if e["dtype"] == "e4m3fn" else 2
            if last and last != kind:
                issue += rates["turn"]
            last = kind
            traffic[e["role"]] += count
        elif share_math:
            unit = "arithmetic"
        issue += rates["issue"]
        duration = rates[kind] * count
        demand[unit] += duration
        finish = max(available[unit], ready, issue) + duration
        available[unit] = finish
        end.append(finish)
        if kind == "store" and plan.get("output_leases"):
            issue = max(available.values()) + rates["fence"]
            fences += 1
    return dict(last=max(end+[issue]), services=dict(demand), logical=dict(traffic),
                barriers=fences, issues=len(end))


def scenarios(plan, rates):
    costs = []
    for share_dma in (False, True):
        for share_math in (False, True):
            ranks = [estimate(plan, r, rates, share_dma=share_dma, share_math=share_math)
                     for r in range(plan["cores"])]
            tail = max(r["last"] for r in ranks)
            # Fully shared traffic is an alternative lower bound, not additive.
            demand = sum(r["services"].get("dma", 0) for r in ranks)
            costs.append(max(tail, demand))
    return tuple(costs)


def counters(doc):
    """Use decoded per-rank paths, including backend-reintroduced work."""
    rows = doc["per_rank"]
    require(rows and len(rows) in (1, 2, 4), "rank count")
    fields = ("nt", "writes", "bytes", "store", "fence", "load", "vec", "switch")
    require(all(type(r.get(k, 0)) is int and r.get(k, 0) >= 0
                for k in fields for r in rows), "counter")
    def column(k):
        return [r.get(k, 0) for r in rows]
    values = [max(column(k)) for k in fields]
    values.extend([len(rows), sum(column("bytes")),
                   max(column("bytes")) - min(column("bytes"))])
    return [log1p(x) for x in values]


def predict(training, docs):
    """Interpolate the two host segments and the complete duration independently."""
    require(len(training) >= 2 and set(training) <= set(docs), "training")
    require(all(len(v) == 3 and all(isfinite(t) and t >= 0 for t in v)
                and v[2] > 0 for v in training.values()), "measurements")
    keys = [doc["digest"] for doc in docs.values()]
    require(len(set(keys)) == len(keys), "duplicate body")
    x = {t: counters(doc) for t, doc in docs.items()}
    def score(item):
        weights = {u: 1 / (0.05 + dist(x[item], x[u])**2) for u in training}
        return [sum(w * training[u][j] for u, w in weights.items()) / sum(weights.values())
                for j in range(3)]
    return {t: score(t) for t in docs if t not in training}


def shortlist(predictions, classes, count=2):
    """Break near ties by diversity, never by perturbing estimated latency."""
    require(type(count) is int and count > 0 and predictions.keys() == classes.keys(),
            "budget")
    require(all(isfinite(y) and y > 0 for y in predictions.values()), "predictions")
    pending = sorted(predictions, key=predictions.get)
    keep, seen = [], set()
    while pending and len(keep) < count:
        best = pending[0]
        limit = predictions[best] * 1.01
        take = next((k for k in pending if predictions[k] <= limit and classes[k] not in seen), best)
        pending.remove(take)
        seen.add(classes[take])
        keep.append(take)
    return keep


def scaling_domain(rows, cols, width, ranks, mode):
    """Validate the contiguous linear study and its inverse row-major view."""
    from .rv_stream_domain import tile_domain

    require(mode in ("strong", "weak") and type(ranks) is int and ranks in (1, 2, 4),
            "scaling mode or rank count")
    logical_rows = 2048 if mode == "strong" else 512 * ranks
    require(all(type(x) is int and x > 0 for x in (rows, cols, width))
            and width == cols and width in (4096, 8192, 16384)
            and rows * cols == 2048 * logical_rows, "scaling extent")
    d = tile_domain(rows, cols, width, ranks)
    extent = 2 * 2048 * logical_rows
    step = 2 * 64 * width
    starts = [base for values in d["bytes"] for base in values]
    require(starts == list(range(0, extent, step)) and starts[-1] + step == extent
            and len(set(d["work"])) == 1 and d["work"][0] > 0, "scaling partition")
    return dict(mode=mode, logical=[logical_rows, 2048], ranks=ranks, domain=d,
                last_exclusive=extent, starts=starts)


def check_scaling(record):
    """Rebuild the physical task addresses after native replay."""
    policy = record["regions"]["policy"]
    expected = scaling_domain(record["rows"], record["cols"], record["width"],
                              policy["cores"], record["scaling"]["mode"])
    require(record["scaling"] == expected and record["starts"] == expected["starts"]
            and record["regions"]["ownership"] == expected["domain"]
            and policy["distribution"] == "linear" and not policy["rotate"]
            and not policy.get("reverse_odd", False), "changed scaling identity")
    return expected["starts"]
