# Cross-output reuse in the experimental RV pipeline

A panel describes a cluster of complete outputs. A rank owns an aligned rectangle
of that grid. The first grid dimension partitions M and the second partitions N.
Every output has one owner. Reduction steps run in increasing K order on that
owner. A finite calibration prefix keeps the original pitches and limits the
output domain to the first clusters of the inner loop.

## Representation

`rv_stream_panels.panel_graph` builds a template for a typed, dense, no-alias
operator. Each input definition carries the base role, relative rectangle,
element type, scope and semantic dependencies. A second use of the same
definition adds a reader. The outer induction variable determines the epoch.
A change of the epoch reloads a loop invariant. Applications with aliased inputs,
partial edge clusters or incompatible strides must select a different path.

The NT path keeps separate FP32 accumulators for the output rectangles. For a
single K step it uses an overwrite with no accumulation update. The final
conversion is followed by a store and a drain before reusing the output slot.
The allocation pass returns a concrete map for every operand and accumulator.
The test adapter checks these bytes against the submitted replay and the
target allocation problem. Only the opt-in path consumes this map.

The typed path emits tensors from the same graph. An E4M3FN weight requires a
conversion and a matching scale group before BF16 dequantization. Two adjacent
64-element K segments can use the same scale. The converted weight has its own
consumer list. The bias path adds the vector in FP32 after the last reduction
step. SiLU can be omitted for a separate bias-only graph. Enabling downstream
pipelining is an independent compiler choice. Final layout, instruction order
and any additional reloads need verification in the resulting module.

## Evaluation

Run the output-panel, panel-consumer and panel-cost unit tests from
`testing/python/tpu`. The independent consumer reconstructs the rank rectangles,
the validity of each read across outer epochs and the precision of every
intermediate. It checks the complete consumer lists, group boundaries and
exactly one write per output. The tiny single-step graph admits two orders,
corresponding to its two input loads.

`rv_stream_panel_cost.timeline` exposes separate resource hypotheses. Integer
costs are supplied by the caller. The fluid variant splits bandwidth using
rational arithmetic. Keep the original and replayed maps distinct, retain
near-tied structural alternatives, and deduplicate the terminal command paths
including their operands. Search costs and logical traffic are estimates.
They cannot establish completion, physical engine overlap or memory bandwidth.

The experiment leaves production selection disabled. A valid graph still
requires independent checks of the emitted paths, allocation, ABI, lifetimes,
reduction mode and numerical contract before any separate execution review.
