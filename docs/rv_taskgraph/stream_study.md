# Opt-in single-core RV stream study

The entry point is `tilelang.engine.rv_stream_lower.generate`. It takes an already lowered
device module, RV target, binary operation, dense view, tile width and a registration
identifier. It returns the assignment record, assigned TIR and two guarded test sources.
It has no JIT registration, launch mechanism, runtime discovery or permission to execute.
A rejected request raises an exception. The ordinary lowering path is unchanged.

## Data and scheduling

The experiment covers a dense, no-alias, single-core FP16 binary operation with exactly
2²² elements. A caller using a different two-dimensional view must establish that the
three contiguous element sequences are unchanged. Subtraction preserves left and right
identity. A view specifies a real lowered loop nest. Its regions, types, bounds, roles
and storage scopes are validated before reconstruction. Output coverage uses half-open
row intervals with no padding in global memory.

Each tile contributes two reads, arithmetic and a write. Readiness includes producers,
the last use of a slot before overwrite, and a bounded prefetch distance. For a selected
priority, list scheduling compares up to 27 role multiplicities and three distances.
The score prioritizes wave count, then occupancy, slot count and distance. One wave may
contain three transfers and arithmetic. This is a logical grouping. Physical execution
and queue occupancy remain unknown. The consumer independently follows values through
slot reuse and checks the drain at each logical window boundary.

The assigned module reuses the native allocation problem and address replay. A bounded
bank-stride family rejects overlapping ranges, including slots spanning multiple banks.
The exporter only folds a repeating subtrace if it matches operation and register roles
and all of its origins translate by a common byte increment. It checks synchronization
periodicity separately.

## Experimental assumptions

The exporter supports per-wave, per-window, first-reuse and exit synchronization.
Parallel scopes do not count as completion. The less synchronized policies depend on
ordered configuration consumption and address dependencies that protect all required
reads and writes. Fixed descriptor allocation separates arithmetic and transfer roles.
Partial configuration updates require the untouched fields to survive intervening
commands. Unknown clobbers preclude reliance on the affected field. Global dense and
explicit stride encodings have separate eligibility checks.

Use the full-write, per-wave policy for a conservative comparison. Neither this option
nor the other policies bind the general wait provider. Keep both source guards in place.
Validate the actual linked path, including predicates, tags, operand order and scope
writes, before considering an isolated experiment.

## Feedback and evaluation

`rv_stream_feedback.rank` compares complete matched blocks against an independent
image catalog. Each observation needs a unique session and the same clock, endpoint,
host, runtime and input cohort. The caller validates raw timing and termination evidence.
A selection run may generate new proposals or choose a supported implementation.
Evaluate frozen finalists on separate paired data. Whole-block resampling keeps the
shared conditions of each comparison. Use host latency terminology when the timing
interval includes host-side synchronization. No wait count establishes physical overlap.

## Joint search in the isolated exporter

The ordering pass supports an independent permutation per wave and a bounded
ready queue. The ready queue preserves role order. It checks the next reader
and the previous user of a reusable slot before advancing a cursor. With two
copies per role the four-tile value-flow space has 58,158 words. The bounded
search keeps representatives by cursor and recent issue directions, so it
can miss a winner. It estimates publication, release, contention and drain
costs. The estimates provide no completion guarantee.

The layout pass enumerates role permutations of equally sized slots, then
optionally adds spacing. Each score integrates row bytes across bank
boundaries. The weighting of neighboring groups, DMA direction, bank ports
and register materialization is a hypothesis. A host can use
`reviewed_choice` to re-enter the native assignment pass with another policy
when the first fails review. Only a successful independent check can return
a candidate. Keep the original compact layout available.

A partition specifies the horizontal interval for each load, arithmetic
operation and store. The full row pitch stays fixed. A full store needs all
of its producer fragments. Version ownership advances separately for each
fragment, and the last user precedes the next overwrite. The assigned TIR
reader checks pointer scopes, element types, buffer identity, task sequence,
addresses and region spans. Uniform subdivision of every stage can duplicate
an existing narrow tile and should be deduplicated before measurement.

For paired selection, use a common anchor within each complete block and
rank the median log latency ratio plus one quarter of its median absolute
deviation. Reserve a separate input and balanced blocks for confirmation.
Keep slow samples. Use joint block resampling to preserve pairing, and report
uncertainty for each operation. These APIs are experimental. They leave
ordinary lowering, automatic application and wait contracts unchanged.
