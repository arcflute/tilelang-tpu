# Panel granularity and adjacent preparation

The experimental stream path accepts `granularity=1` on supported complete
panels. It keeps the existing ABI and production gates. Omit the option
to use the earlier domain. The example uses the standard library and
does not load the runtime. From the checkout root run

```sh
python3 -IBS testing/python/tpu/rv_granularity_demo.py gemm --height 512
python3 -IBS testing/python/tpu/rv_granularity_demo.py w8a16 --turns 5
python3 -IBS testing/python/tpu/rv_granularity_demo.py bias_silu --trace
```

## Choose the geometry

Start with `rv_stream_granularity.structures`. The iterator includes
infeasible trials so that callers can retain the first rejection reason.
Build the panel graph for each proposal. At a fixed grid and resident row
count, vary the per-product height and number of row consumers together.
For example, two height-256 products can share the same weight region
while a single height-512 product consumes that region once. The input
transfers, the accumulator footprint and the number of conversion
destinations still need separate accounting.

| Setting | Effect | Check before accepting |
| --- | --- | --- |
| groups | Splits the rank grid along rows | Exact partition and column strides |
| cluster | Sets consumer counts along each axis | Same input region, type, scale group and version |
| wave | Bounds a group of output operations | Every join stays within a wave |
| merge | Sets the number of contiguous output tiles in one rectangle | All source casts and the row stride |
| slots_out | Reserves conversion destination slots | Exclusive byte intervals until safe reuse |
| epilogue_rows | Slices the typed postprocessing loop | Complete reduction before every FP32 slice |

The single-output case has a real destination lease. Check the actual
allocated descriptor in this case too. Split reductions use their own
accumulation contract. Quantization groups stay fixed as the height of a
product changes. A typed backend can change addresses and issue order.

## Build a schedule

`rv_stream_ready.propose` advances one ready event at a time. It keeps the
current matrix and tail order and moves independent actions for the next
column panel. The window requires resident X, a complete reduction, one
wave and at least two iterations. The native form also requires a joined
output for a multi-product wave. A native drain stays adjacent to its
store. The search can place the next load after a matrix or after an
output conversion. The typed form can schedule several preparation
actions while respecting value edges. Expand the resulting motion on all
iterations and verify that the last turn has no speculative input.

The prefix simulator accounts for work already admitted. Publication,
service completion and credit return can occur at different times.
Unfinished work on each resource and a dependency path estimate guide
pruning. These scores depend on an assumed configuration. They never
establish a safe overwrite boundary. Inspect the returned status for a
bounded search or a dead end. An exhausted search can return no plan.

## Validate, rescore and migrate

Allocate every retained candidate again. Check actual half-open ranges,
descriptor histories, all readers, waits and final writes. Inspect both
linked targets before counting commands. A command sequence can be shared
by several source proposals. Track the source aliases and count distinct
bodies separately.

Use `rv_stream_refinement.calibrate` on one training pool at a time.
`nominate` alternates between nearby structures, a geometry change and
coverage. Freeze held-out predictions before collecting test observations.
For a new shape, `transfer` first tries exact divisors and preserves the
tile when possible. An empty result requires replanning. Each changed
partition needs fresh address and coverage checks.
