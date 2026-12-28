# Rank-local N iteration schedules

This is an explicit compiler experiment for full-K NT panels. It has no
runtime entry of its own. The default compiler, ordinary C generation and
execution eligibility are unchanged.

## Two independent controls

The existing wave's `ahead` collects prerequisites of later outputs within
one cluster. An invariant input can already have all of those readers.
`rv_stream_iterations.proposals` instead considers the next N cluster in
the same work item's row. Its `after_nt` counts matrix issues in the
current cluster. A cut at an internal wave boundary follows the complete
store and its wait. A cut after the final matrix precedes the conversions.
The absence of a cut gives a useful control with the same buffer policy.

Use the existing panel NT `generate` function with an explicitly lowered
module. For example, for a compatible two-wave cluster one can request
`n_pipeline=dict(versions=2, after_nt=3)`. Omit `n_pipeline` to keep the
original loop form. The new path requires X residency, a row traversal, a
single full-K weight producer per cluster, packed placement and matching
rectangular wave and output depth. It bounds expansion and rejects unsupported
combinations. Search proposals are subject to allocation and descriptor limits.

The template covers one row of clusters. X loads precede the N sequence.
The first W is loaded locally. Each subsequent W belongs to the following
logical iteration even when issued earlier. The final turn cannot fetch past
the local partition. A separate M loop restarts the relative template. The
assignment IR spans all partitions, while the generated body uses the selected
rank's global offsets. For grid (rows, columns), rank quotient selects M and
remainder selects N.

## Value and storage lifetime

The graph retains every original SSA edge of a joined store. A register
number and a lane-local address are distinct resources. An accumulator
is indexed relative to the cluster. The owning output and input regions
use absolute matrix coordinates. Reader lists and the previous writer of
each slot distinguish successive versions. A reuse needs the drain that
protects the previous final reader. The emitter records descriptor definitions
and references in both targets. A descriptor's last reference is an issue
coordinate. Data visibility, snapshot at issue and hardware completion are
separate obligations. Auxiliary state and physical overlap require their own
evidence. No instruction is entitled to remove a wait on the basis of a cost.

The generic graph can also represent a transformed weight and additional
epilogue readers. Native lowering here targets the full-K dense NT contract.
A typed backend must verify conversion and scale generations, register
allocation, scheduling and its own linked artifacts before transfer.

## Validation

The standard-library consumer in `testing/python/tpu/rv_panel_iteration_decode.py`
accepts normalized field writes from independently recovered command paths.
It determines the global weight coordinate from the actual operands, checks
the register and memory versions, records all users and then compares
the measured issue coordinates with the requested cut. Compare complete
role and coordinate sequences separately from calls with operands. A changed
entry name, a physical slot rotation and an earlier issue answer three
different questions.

The unrolled single-slot form controls for code size and branch changes.
The rotation-only form then isolates the extra storage and descriptors.
Use the latter as the reference when changing the issue position. Report
the resource model assumptions separately from any future timing results.
