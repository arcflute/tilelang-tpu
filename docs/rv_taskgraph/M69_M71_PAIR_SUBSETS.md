# M69–M71 · Splitting verified load and Add groups

## Entry and scope

The explicit `rv_mixed_preview.subset_study` option requests a protected
description after an independent role allocation and serial audit. It
requires the serial route of `rv-order-v1`, the two input roles and their
output, P0 and a static, unaliased FP16 tile program. Omission leaves the
previous interfaces unchanged. The original kernel source stays in the
normal lowering result. The description lives under
`rv_analysis["mixed_preview"]["pair_subset"]`.

The input is the role comparison, including the actual allocated module,
ordered task origins, configuration events, source calls and verified
original waits. Every eligible boundary already belongs to the mixed
plan. This pass preserves issue order and splits or keeps its existing
independent load and Add pairs. A bit is consumed at each pair in time
order. Zero inserts a full completion request between the two operations
and uses the serial load descriptor. One uses an independent destination,
issues the load, configures the Add and waits after both issues. The
wrapper retains its separate synchronization. The descriptor-only
serial control remains a separate comparison.

## Evidence and choice

The request version is `rv-pair-subset-v1`. The `actual` domain accepts
only version and domain and reports UNKNOWN pending a provider. For
`synthetic_test`, supply the explicit serial premises in `SERIAL_GUARDS`,
a Boolean `frontier` and a list of policies. Each policy contains
`credits` (one or two), `uses`, `lifetime` (none, once or per_group) and
one site per original pair. See the request builder in
`testing/python/tpu/test_rv_pair_subset_integration.py`.

| Site information | Decision |
| --- | --- |
| Independent state, progress and safe late writes, free reads | F, eligible |
| Same premises, DMA publication required before both reads | B, legal but gains no free reads |
| Missing premise or undetermined read edge | U, split |
| Contradictory premise | X, split |

The three site fields are `disjoint_state`, `progress` and
`late_write_safe`. The edge is `free`, `read` or `unknown`. The compiler
filters infeasible choices by credits and spare uses before emission.
A suffix dynamic program maximizes F pairs, minimizes acquisitions and
then prefers the leftmost opportunity. A separate enumerator checks
the winner. The all-split baseline is checked for every supported study.
A full diagnostic frontier needs explicit free and read-gated policies
with reusable descriptors. It covers at most four sites and sixteen
different outputs per assignment. Several policies can refer to the
same output. The automatic results remain distinct from the frontier.

The native description function consumes the assigned TIR and typed
source calls, original events and a per-rank table. The recorded use
count and lifetime describe the chosen leases. A single use can reserve
the register until exit. Reacquisition requires a separate per-group
return premise. Every marker covers the exact cumulative issue prefix.
A checker reconstructs the view and configuration segments, physical
operands, generations, ordered uses and rounded tile values. It checks
the strongly drained state traversal against a graph of action
predecessors. A publication-only constraint can leave both inputs read
before DMA publishes. The number of publication orders alone cannot
establish that the reads waited.

## Interpretation

Each emitted source begins with an unconditional rejection guard.
No subset route binds a wait, assigns hardware descriptor ownership,
enables scope controls or changes kernel admission. The role allocator
may remain bounded even when all subsets of that allocation have been
checked. Unsupported inputs and invalid bindings keep the ordinary
source. A timed-out traversal is inconclusive.

A late setup can tolerate a transient issue-time write that precedes
the complete Add configuration. An asynchronous write after configuration
can invalidate both setup orders. The preconfigured variant separately
requires preservation of prepared settings across issue.

The supplementary receipt checks in `testing/python/tpu/rv_receipt_checks.py`
require externally pinned identities, exact return types, complete stream
accounting, distinct claims, consistent register saves and restores, and
the constructor relocation chain. They complement the ABI and instruction
trace checks. No receipt grants execution.
