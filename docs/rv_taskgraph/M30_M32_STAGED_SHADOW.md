# Address evidence, asynchronous phases and bounded mixed search

The compiler-only mixed preview accepts the following optional keys in
`rv_mixed_preview` on the existing RV explain path. All default to off or
absent. The input still needs explicit scenario, budget, credits and reserved
intervals. The primary example uses this dictionary.

```python
dict(scenario="P1", budget=256, reserved=[], credits=2,
     staged=True, adaptive=True, attempts=4096, width=6)
```

| Option | Offline meaning |
| --- | --- |
| `staged` | Require an exhaustive synthetic stage check on the reference and each observed selection attempt. |
| `adaptive` | Screen impossible positions, reserve work for a continuation and allow verified complete alternatives on search truncation. |
| `prefer_load` | Within otherwise tied structural costs, penalize store-first DMA pairs. |
| `class_limits` | At total two, explicitly request `dict(tensor_dma=1, tensor_arithmetic=1)`. |

The last three options imply the stage gate. The bounded beam and the
three original strategies consume the same resource context. The new
class limits participate in context signatures, admission, placement and
rebound verification. A synthetic DMA class says nothing about the number of
physical engines. A verifier or oracle failure stops selection. Ordinary
compilation has already finished and returns its original source.

## What constitutes a placement failure

The live pass reads assigned modules through the existing native checks.
The replay reader walks a bounded version of the TVM object graph. It follows
the module function map and the selected function's attributes. It checks the
target, parameter and local buffer ownership, uses, offsets, FP16 geometry,
liveness, capacity, banks, padding and distinct slot addresses. Attribute
order can vary. Unknown shapes and unsupported formats fail closed.

The original-order and reordered modules each retain their problem and
greedy IR for comparison. If greedy placement fails, the checker reconstructs
the earliest separate aligned reservation in native buffer order, excluding
reserved ranges. A contradictory receipt stops the search. A reproduced
sum over budget rules out the current independent slots. A strategy failing
to fit the address space does not prove global infeasibility. Historical
observations without intermediate IR may be checked for final address
consistency only. They cannot justify retrying a failed placement.

## Stage oracle

The input adapter uses the independently parsed native attributes and C
groups. Reference values are rebuilt from the original task order, including
every read before its local redefinition. A formal coordinate ranges over
each equal-shape full tile. Distinct external identities include the parameter
and region. Add retains ordered operands, task identity, FP16 rounding and
saturation. No lane-to-element map or floating-point execution is inferred.

Each issue opens data leases and consumes credit. The following transitions
are interleaved by breadth-first search.

- Last configuration read precedes release. P0 retains descriptors through
  the group. P1 releases only complete source-bound DMA descriptors on
  return. P2 tests complete issue capture. A new write to the same field
  needs release even for identical bits.
- Each operand can be read late and released separately. All reads precede
  the result and its write. The write and configuration read precede
  publication. Device visibility, target reuse, synthetic output observation
  and credit return can follow independently.
- The full prefix wait can return only with all required rights. The ABI
  wrapper grants none. A weak-wait experiment preserves outstanding leases
  and credit across groups.

State keys contain the host position, every task's outstanding phase bits
and the writer of each physical location. The host position fixes register
generations. A wrong read fails immediately, so each completed read on a
surviving branch has a unique source value. The explorer carries all
distinguishable states through waits. Only singleton cuts permit multiplying
per-group publication counts. Retaining publication histories and eager
whole-operation permutations provide separate cross-checks. No search or
plan verdict supplies the oracle's expected values.

The compiler limits each check to 100,000 states, 1,000,000 transitions and
30 seconds. Truncation is BOUNDED. At least one terminal and no deadlock,
incorrect read, live overwrite or residual exit are required. The adapter's
input digest binds the source program, allocation index, request, options,
actual IR, protected text and observations. An invalid test trace is a
counterexample in its chosen model only.

## Search boundary

For `r` remaining tasks there are at most two group-boundary choices and
two write slots per task. The adaptive expansion reserves up to
`2*r*(r-1)` attempts for one subsequent path. The beam records each
layer's available width, screened actions, attempted placements and
heuristic pruning. Partial paths are never ranked. SEARCH_LIMIT remains
visible when a complete older candidate survives. No restart receives a
fresh budget. A control and up to four ranked candidates can go through
materialization. Rank uses body waits, cross-iteration mixed groups,
reservation, live union, optional DMA direction and stable order/version
ties. These are structural choices without a timing model.

The text remains guarded by an unconditional compilation error. Body wait
markers are unbound. No SDK, host, board, execution or production permission
is derived. The prior first-entry count-period question stays open.
