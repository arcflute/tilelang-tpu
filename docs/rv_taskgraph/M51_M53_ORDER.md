# RV references and preconfigured issue

The existing RV task graph supports three additional, explicitly requested
descriptions for the static full-tile FP16 Copy/Add subset. The source,
address and phase checks run on the CPU. None of these descriptions can
be built or launched. The ordinary compilation result is unchanged.

## Request and trust boundary

The compiler-only integration fixture in
`testing/python/tpu/test_rv_order_integration.py` shows the complete request.
Use the existing P0 study with total credit two, one DMA, one arithmetic,
a synthetic descriptor pool, execution and address studies, the checked
prefix, load reference and role layout. Set `order_study.version` to
`rv-order-v1`, its domain to `synthetic_test`, and its route to `reference`,
`serial` or `first`. Omit both `snapshot_study` and `scope_text`.
The last route requires each named premise in `rv_order_check.GUARDS`.
A true flag is a modeling assumption with no authority over hardware.

An absent controller has its own identity, `NOT_REQUESTED`. Existing V3
requests can independently describe zero actions, withhold a result for
lack of evidence, or fail verification. None of those requests silently
requests this comparison. Existing conditional sampling reports remain
diagnostics. The new route makes no scope plan, snapshot transition or
V3 call. Mode selection for the real workload remains unknown.

The independent consumer checks the three original IR identities and
source projection, original selection and separate role comparison. The
comparison must bind to the exact assigned module used by native code.
All variants reuse that assignment within one request. The regular winner
is unchanged. Address planning and trials share the existing 4096-vector
and four-replay limits, including failed work. One failed required check
invalidates the experiment. The caller still receives its ordinary C.

## Three descriptions

| Route | New artifact | Observation |
| --- | --- | --- |
| `reference` | S_ref | The original assigned module keeps its loop. The native reference printer requests a full wait after every operation. |
| `serial` | S_order in addition to S_ref | The role-matched schedule keeps each prefetch and value version. Every issue ends its group. |
| `first` | G_pre in addition to both references | The first checked independent load and arithmetic pair retains its group. Every other task is serialized. |

Both new native global functions are description-only. The serial
reference checks a bounded original region and emits a guarded source
with the historical per-operation wait shape. The ordered description
accepts the original V2 events, source call nodes, assigned IR image,
route and a second instruction table. It checks the original mapping
before refining the groups. Both carry an unconditional first-line
rejection. The ordered wait is an abstract marker whose final two
arguments identify the proposed tag and engine. It has no SDK binding.
The wrapper stays separate. The Copy-only conditional rule is unchanged.

G_pre retains the pending load's typed operands while initializing
views. Native emission finishes both configurations, emits the original
two issues consecutively, then requests the group wait. The spare TR is
taken from the validated pool and the actual source binding. Preparation
does not move across a wait. Each native segment records the source task,
part and byte range relative to the function. A delayed descriptor still
belongs to the load. A parser checks each range and every input against
the assigned facts and previously verified V2. No protected text is
edited to produce a different program.

## Data and model checks

The value checker follows definitions, ordered operands, consumers,
per-lane byte intervals and writeback in source and issue order.
A finite binary16 projection checks 128 logical coordinates per tile
and rounds after each Add. Tags preserve operand identity even when
floating-point sums agree. Full-tile coordinates make no claim about
the physical element-to-lane mapping. A returned descriptor can coexist
with a live prefetched tile.

The phase checker and an independent partial-order enumeration model
configuration of both tasks before submission. They distinguish a gate
on either first input read from a gate solely on publication. Bounds
are 100000 states, 1000000 transitions and 30 seconds per traversal.
The separate five-action projection enumerates 20 legal orders for
one load and one Add. It omits asynchronous ownership and publication.
It detects the first stale read if the load overwrites a live input.

| Iterations | S_ref and S_order body waits each | G_pre body waits | G_pre unrestricted states | Publication orders |
| --- | ---: | ---: | ---: | ---: |
| 2 | 8 | 7 | 9433 | 2 |
| 3 | 12 | 11 | 10053 | 2 |
| 5 | 20 | 19 | 11293 | 2 |

Each source also has one wrapper wait. The checked examples include a
reservation that moves the prefetch to the next aligned position.
The old dual Add case retains its own V3 regression. The new study
does not infer general operator coverage from these examples.

## Missing real guarantees

Before the pair, prior work must have returned configuration ownership
and made the arithmetic sources visible. The numeric modes must be
independent of the transfer. Implicit issue, dependency and callback
effects must preserve the prepared arithmetic configuration. Descriptors,
views and referenced data must remain valid for their individual leases.
Acceptance, progress, completion, release, visibility and credit return
are separate premises. Host observation and exit require separate proof.
An intermediate wait would also need to preserve unissued configuration.
This route introduces no such wait and never moves configuration across
an existing one.

The comparison changes grouping, register selection and configuration
timing. Counts and publication orders carry no latency estimate. The
real provider is unchanged, SDK waits remain unbound, and all execution,
automatic application, production and board permissions remain closed.
