# Bounded search for partitioned streams

The research path keeps the existing experimental entry points. Neither the
cost model nor any test result changes production scheduling or grants wait
elision.

## Comparing candidates

Start with complete output ownership. Verify that a continuous view preserves
the original linear index. Record the logical rank count, tile sequence for
each rank, local versions per operand, prefetch distance and exit drain
separately. The number of tiles per rank gives no physical overlap guarantee.

Generate feasible ready orders from several priorities and local exchanges.
A state includes the ownership map and the fragment order. Rebuild the
allocation problem for each distinct structure. Recover placements from the
native assignment pass and retain both the structural identity and the
realized addresses. A repeated placement only rejects that point. Compare
the final lowered command stream as a third identity, retaining all stride,
configuration and control operands. Entry names alone cannot separate two
schedules.

The multi-client timeline uses per-rank issue clocks and directed dependency
edges. Private service, contention by direction, a common port and fluid
sharing are hypotheses. The objective uses completion of the slowest rank.
Use consistent time units, including setup costs. Never use a predicted
completion to drop a dependence or authorize a write. A small graph oracle
counts orders with a prefix bit set and keeps each timed path separate.
A truncated search provides an incumbent and a coverage count.

## Rectangular reductions

For a transposed right operand, partition the output grid and keep the full
reduction within each owner. Check the first overwrite, ordered accumulator
updates, narrowing and writeback. Check both coordinates when changing
between column traversal and alternating row direction. A diagnostic prefix
retains the parent pitch and buffer sizes. Verify the untouched output
sentinels separately. Prefix results never qualify the full domain.

Typed graphs keep the group scale and the bias as independent operands.
A local fence request is available only for a serial graph with backend
pipelining disabled. Its presence in the source cannot establish that the
target actually emitted the required waits. Reject unsupported lowering
and audit both the internal primitive sequence and the wrapper before
attributing a serial baseline.

## Review

Run the streaming tests in an isolated Python interpreter. Compare ownership,
native addresses and rank-specific terminal control paths with an independent
consumer. Keep calibration and selection separate from held-out confirmation.
Balance the order of all roles within complete blocks. Resample whole blocks
and form ratios from column medians. Report missing cells separately.
