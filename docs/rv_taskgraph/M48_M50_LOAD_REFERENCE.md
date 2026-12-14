# A serial load pair as a diagnostic reference

All options here are off by default. They extend the compiler-only mixed
preview for static, non-aliasing FP16 tiles, conservative configuration
lifetimes, a synthetic descriptor pool and full prefix drains. They confer
no wait binding, runtime or device permission.

## M48 — compare definitions before comparing addresses

Use `load_reference="rv-load-reference-v1"` alongside the existing execution,
prefix and V3 scope requests. See the
[compiler fixture](../../testing/python/tpu/test_rv_load_reference_integration.py).
The first arithmetic expression supplies two ordered definition IDs. Follow
each definition through its original operands, iterations, consumers, storage
version, register generations, observed issue and next wait. An independent
walk resolves reads before defining the output in the original program.
The comparison requires the two leading loads and the original consumer in
the serial control. It retains the actual next task in the selected plan.
The original C has no additional data waits. Shadow waits only establish
corresponding positions.

The compiler binds the original request, full ranked pool, original placement,
each checked trial, terminal decision and export. Replaying saved data also
requires revalidating those roots. Neither a local text match nor an artifact
digest authenticates an input. The idle-pair diagnostic `rv_issue_samples.residue`
checks inactive bytes under the explicit single-subject and complete-writer
assumption. Clearing the selector does not restore the old snapshot. An
unknown writer can invalidate the proof independently of the numeric samples.

## M49 — constrained experiment on a fixed schedule

The [role fixture](../../testing/python/tpu/test_rv_role_layout_integration.py)
adds a `role_study` dictionary with version `synthetic-role-placement-v1`,
`roles` set to `inputs` or `inputs_and_output`, a positive `attempts` bound
and `replays=1`. Use at most 128 subsets and 16 actions per layout so the
paired request stays within the original control budget. Each layout gets
2.5 seconds for subset search. The original strategy consumes the shared
placement budget first. The request permits 4,096 complete vectors and four
additional native address replays in total. A missing candidate, an invalid
reference and a bounded prefix have separate meanings.

Read each fixed address from its serial definition and resolve the mixed
owner from the corresponding write. Keep the schedule and all consumers.
At most two owners remain free. Charge aligned full vectors in owner order,
including rejections. Check half-open ranges, capacity, reservations, distinct
owners and each previously separated arithmetic operand pair. Rank geometric
contacts, reservation, highest end, changed owners and the full address tuple.
The checker unpacks a mixed-radix index independently. The best seen vector
is only a shortlist entry until native replay, IR and C checks, symbolic flow,
physical leases, conditional edges and strong stage verification succeed.

The experiment is exported separately as `role_comparison`. Its singleton
decision describes the actual matched layout. Its change count relative to
the original native assignment is in the study record. Geometry never
overrides the primary decision. The observer can emit a protected V3 only
with comparable equal edges and a separately checked conditional overlay.
Equal contact scores do not imply equal historical fields. No score
estimates latency, memory saved, or physical concurrency.

## M50 — read-only record associations

`rv_load_records.read` takes a validated reference and explicit in-memory
records. The [fixtures](../../testing/python/tpu/test_rv_load_records.py)
specify the limited grammar. Missing data and pinned host-only observations
cannot supply command instances. Only a synthetic, ordered, one-copy trace
can exercise the complete association. Track acceptance before worker
execution and before host return, with no order between these two successors.
Verify each publication against the individual copy and epoch. Check the
synchronization copy and both comparison sides before returning from the
wait. The independent reader walks the two predecessor chains in reverse
from the required evidence. Both readers share the wire grammar.

Identity changes, incomplete data and explicit contradictions have distinct
outcomes. Each data right has its own observation. Visibility cannot be
inferred from equal counters. The first load can remain covered when the
second is missing. No record provides a real model certificate, a mixed
wait implementation, or authorization to compile guarded text.
