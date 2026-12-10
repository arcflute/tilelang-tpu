# M16: entry state and pending work

Configuration hoisting remains unadmitted (outcome B, H=0). The existing
proposal, prefix validator and actual-C checker are unchanged. This batch
strengthens their refusal tests and narrows the static entry proof boundary;
it does not implement new native lowering.

An allocated configuration object, an initialized execution engine, and a
completed submission epoch are separate facts. A local counter snapshot cannot
establish that all queues and workers are idle. An entry routine may reuse
objects or bypass polling; a poll may also dispatch previously queued work.
Entry admission therefore needs the actual initialization branch, producer set,
wait coverage and object lifetimes together. A current Copy-only kernel does
not constrain work from initialization or earlier calls.

The bounded review separates synchronous initialization writes and host-copy
completion from execution-engine work. It also keeps command-storage decoration
separate from the engine graph used by waits. These partial relations do not
prove an entry-wide pending-work invariant. The three configuration/wait
commutation obligations retain UNKNOWN; there is no established conflict in
the recorded Copy execution and no new guarantee provider.

Tests now include an independent synthetic counter/queue witness and a
read-modify-write observer counterexample. Real-IR checks rebuild evidence after
untrusted entry claims, confirm refusal, and reject an early consumer even when
the final drain remains. Synthetic witnesses are tests of reasoning boundaries,
not observations of SDK queues or hardware behavior.

The guarded compiler test covers Copy N=1,2,5,8 and compares ordinary R,
full-wait C0 and legacy C1 with their own immutable literal controls. C0 retains
3/5/11/17 waits and at most one modeled Copy in flight. This bound says nothing
about unclosed background work. Actual-C, prefix, identity, scope and fallback
checks remain active. No native source changed and no CPU rebuild was needed.

Next, bind the last pre-entry poll and its configuration epoch to the selected
worker, prove which producers its counters cover, and account for queued and
executing work plus intervening submissions. Follow only branches still allowed
by that entry; do not replace the missing proof with a caller's clean-state flag
or an added global drain. Native hoisting remains conditional on this proof.
Full kernel and host validity remain unclosed, with automatic application,
hardware and execution permission disabled. No SDK build or model/device run
was performed.
