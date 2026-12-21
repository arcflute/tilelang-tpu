# Bounded work-item and fragment studies

The experimental planning functions have no dispatch capability. They leave
production selection, the provider and automatic application disabled. A caller
must separately establish the supported target, memory geometry, launch mapping,
ABI, ownership, completion and error handling.

## Pipeline

1. Start from a typed, no-alias tensor program. Construct exact output rectangles
   and assign each rectangle to one logical owner. Check the union and all
   intersections. Preserve each operand's actual byte pitch.
2. Build the local value graph before picking command order. Distinguish last
   readers from last writers, with separate identities for each physical version.
   A partial consumer requires coverage by independent producers.
3. Compare feasible schedules in integer ticks, including service proportional
   to transfer length, issue overhead and possible queue serialization. Changing
   the time unit must scale both service and overhead. A cost estimate grants
   no permission to move a buffer overwrite or omit a wait.
4. Materialize whole and split storage proposals. Bind each selected address to
   the native assignment result. Rescore the realized program after changing
   placement or order. Preserve the first complete solution on search truncation.
5. Compare generated calls with the assigned program. Decode work-item paths
   separately and recompute effective addresses, producer coverage, arithmetic
   direction, descriptor generations and termination. Treat unrecognized
   instructions as an open obligation.

## Interfaces and limits

- `rv_stream_domain` checks ownership and finite-order counts. A logical
  work item does not establish that physical engines overlap.
- `rv_stream_hierarchy`, `rv_stream_timeline` and `rv_stream_lower` provide an
  opt-in bounded binary study. Independent bases are available for selected
  split patterns. Compact descriptors require a contiguous view.
- `rv_stream_matrix` represents grouped scale consumers, ordered reductions
  and a typed epilogue. The NT path validates the source reduction, constructs
  a finite prologue, repeating updates and drain, then replays native allocation.
  Explicit stage boundaries and implicit hardware dependences require separate
  review. Split-K is excluded.
- `rv_stream_typed` emits experimental four-argument frontend input from a
  typed graph. The separate CPU frame checker binds the auxiliary operand
  and all guards. Quantized weights and bias use different layouts. A frontend
  output alone cannot qualify a runtime path. A non-pipelined template must
  still demonstrate every required serial wait.

## Reproduction and interpretation

Run the files matching `testing/python/tpu/test_rv_stream_*.py` with a
standard-library interpreter in isolated mode. They cover small exact order
counts, cost scaling, finite bounds, address checks, grouped scales, matrix
tails, typed frames and per-rank ownership.

Keep screening and confirmation independent. Freeze the catalog, endpoints,
inputs, order, quantile convention and missing-data rule before confirmation.
Compare medians on complete paired blocks, resampling entire blocks jointly.
A completion interval may include dispatch, runtime work and a same-stream
event wait. Report its boundaries and retain all successful samples.
