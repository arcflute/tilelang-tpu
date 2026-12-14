# RV source order on a fixed role layout

## Enabling the comparison

Keep the [serial descriptor study](M54_M56_DESCRIPTOR.md) request, including
its independently checked role assignment. Add the top-level preview option
`layout_study="rv-serial-layout-v1"` to that explicit `rv-order-v2` request.
The compiler returns `mixed_preview.serial_layout`. The option is absent by
default. The target remains RV. No snapshot planning, SDK binding or
production transformation is involved.

The comparison answers a specific question. Can the compiler keep the selected
physical slots and execute the original source order under the same abstract
full-prefix waits? The request needs a materialized role trial, a valid
`S_order` and one remaining address replay. Earlier proposals and failed
replays count against the same limits of 4096 vectors and four extra replays.
The serial study does no placement search.

## Derivation and verification

1. Match every unrolled call to a source task, iteration and version. Restore
   whole TIR calls to source order, carrying their spans with them. Preserve
   every owner and route, including the slot holding a prefetched value.
2. Replay those addresses through the native allocator on the restored IR.
   Recheck alignment, reserved intervals, byte extents, allocation lifetimes,
   all uses and the highest end. Compute the peak live union again.
3. Build singleton groups with ordinary load descriptors and one full-prefix
   marker per issue. The description-only native registration
   `target.describe.tilelang_rv_serial_layout_v1` checks the module image,
   ordered source ordinals, instructions and events. It emits guarded
   `S_layout` text. No build or launch registration consumes that text.
4. Independently read the preassignment and postassignment IR. Use the
   verified `S_order` source ranges to check complete view, configuration
   and issue blocks, regenerating the expected wait prefixes in source order.
   Check the prologue, wrapper and exit bytes. Recompute register generations,
   ordered FP16 inputs, lifetimes, completion, releases and drain. The
   comparisons retain separate raw text digests.

An observed comparison reports the new material and verification evidence.
A known conflict invalidates that comparison. A bounded result leaves the
search or verification unfinished. A missing eligible pair is unsupported.
The original verified selection remains available if the extra study fails.

## What the comparison measures

For the small two-iteration graph, prefetch moves the next left input
across one addition and one store. The five-iteration graph has eight such
pairwise order changes. In these fixtures, restoring source order changes
the peak live bytes per lane from 256 to 192. All four slots remain reserved.
The looped reference also changes storage and wait representation. Only
`S_layout` and `S_order` isolate the order of these complete blocks.

A source match, a module digest and a successful run are separate evidence.
The portable tests exercise row substitutions, numerical ties and durable
parent-side claims for offline stubs. A claim costs the full allowance before
a worker can enter. A lost outcome does not restore it. These tests provide
no real authority, runtime semantics, timing or hardware observations.
`SDK_wait_binding=UNBOUND`, `H=0`, production and board use remain disabled.
