# Weight storage and descriptor lifetimes

The experimental NT emitter accepts a separate resource policy with the
keys `local`, `tr` and `gr`. Omitting it selects the previous emitter. A
zero selects the first resource, a one alternates with the next column,
and a two selects the second resource throughout. These are indices into
role-specific choices. Callers cannot supply arbitrary register numbers.

A column is a tile of N within one work item and one M epoch. The first
column loads its own weights. For each subsequent column the source address
advances by the actual global row stride times the weight height. This
address must advance even if all three choices are constant. A fixed second
storage interval leaves a checked vacancy in the packed allocation. It
adds no load. Compare the allocated span, reserved bytes and live bytes
separately.

## Scheduling and replay

1. Enumerate rank grids, complete input regions, retention and wave sizes
   with `rv_stream_resource_search.propose`. The reuse key includes rank,
   strides, element type, grouped coordinates and preparation ancestry.
   A plan requires disjoint external operands. The key is scoped to one
   such plan.
2. Choose a cut in the physical stream after applying output leases.
   Every pending weight occupies storage and the appropriate TR and GR
   resources through the drain covering its last reader. A crossing cut
   requires alternation of all three. A fully drained order also admits
   fixed choices. Verify the interference graph through the wrap and the
   final drain. Never infer permission to overwrite a value from its last
   issue alone.
3. Lower the proposed plan, run the native address pass and recompute
   consumer lists and allocation intervals. The optional replay callback
   runs the same lowering again when attempting a changed placement or
   descriptor binding. Reject any out-of-range, overlapping or prematurely
   reused resource. A singleton column may lose its loop in the input IR.
   The ownership and coverage checks still apply.
4. Recover configuration fields, reads, stores and waits from both target
   paths. A template node can occur many times. Physical issue indices
   count data events, while decoded positions also include individual
   configuration writes. Compare operands and value generations before
   merging duplicate candidates.

The explicit direct geometry path is limited to full-depth FP16 NT
rectangles with a checked binding and a four-tile output lease. The
logical rectangle spans four separately rounded outputs. Count the
matrix instructions in the recovered path independently of the rectangle
height. Larger native rectangles do not widen the grouped-weight contract.

## Other backends and cost

Typed plans can retain prepared weights across consumers or shorten the
preparation window. A staggered vector tail has a completed reduction as
a prerequisite. Backend assignment and reordering must be checked on the
generated path. The native descriptor selection interface does not control
the typed backend.

Use the count score before calibration. For fitted comparisons, split by
physical path and held-out family before calling `fit`. Supply one summary
per training path. Retain an analytical fallback queue for missing or
out-of-range features. The fitted band summarizes training residuals.
Check ranking loss on unseen paths and never train on acceptance samples.
These calculations grant no execution permissions and establish no device
timing or general synchronization guarantees.
