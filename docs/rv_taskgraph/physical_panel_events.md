# Physical panel events and extra weight placement

This opt-in analysis applies to the experimental panel lowering path. It
does not change the default compiler, execution permission or wait contract.

## Projection

The logical graph has a write per result tile. An output lease can join
adjacent writes into a rectangle. In that case the first write names the
packet. The packet reads every conversion in row order. Each conversion
targets its own subregion of the output allocation. Only the packet issues
a transfer and carries the associated drain.

Use `rv_stream_panel_cost.accesses` to obtain the physical issue stream for
a rank. Both the envelope estimator and the scaling study consume that
stream. Plans using the inter-iteration template already provide physical
events. The rolled path uses the validated lease issue order and performs
the join once, before propagating local generations and building reverse
edges.

An issue index is dense in the emitted path of one rank. A template ID is
local to the original panel. The logical member list can contain several
template IDs. Use the issue indices for dependencies and the template IDs
to explain the origin of a command. Retain the entire rectangle, row
pitch, global origin and destination subregion. A last reader is distinct
from a visibility requirement. A release with no known drain stays
unresolved.

The timeline charges a body drain on completion, including the final
packet. Its optional wrapper cost is separate. Under private, directional,
combined and fluid service assumptions, compare the latest rank finish.
Use a positive transfer cost for fluid sharing. Neither a projected release
time nor a favorable estimate authorizes a memory overwrite or wait removal.

## Extra weight placement

The native NT panel option `weight_layout` defaults to `compact`. For a
two-version schedule with more than one real column iteration, request
`separate_bank` to round the extra version up to the next available bank
boundary. Alignment is based on the replay problem. The original ordered
allocations stay fixed. Check the exclusive tail against capacity including
any padding. Count the distinct bytes in the slots separately from padding.
Fail a request that cannot realize the selected policy.

For a controlled comparison, hold the iteration schedule, descriptor
assignments, buffering, tile and drain rules fixed. Decode the generated
path independently for every rank. Check that only address fields of the
extra weight version change. To verify a schedule comparison, restore each
advanced load together with its full descriptor definitions. Check every
command and operand after restoration. Preserve scalar path length and
code size as separate observables. Geometric bank sharing and earlier
issue positions do not establish physical contention or concurrency.
