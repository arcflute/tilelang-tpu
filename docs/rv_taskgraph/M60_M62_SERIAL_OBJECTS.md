# M60–M62 · Serial model object inspection

This study compares two orders of a complete two-tile, single-core FP16
addition on the BM1690E / SG2260E RV target. It adds a compiler-only
description stage after the [fixed layout study](M57_M59_LAYOUT.md).
All ordinary returns, the protected serial descriptions, V2/V3 and
previous Copy waiting rules retain their own contracts.

## Explicit request

Start with the no-control P0 role study. Request both inputs and the
first output, the load reference, mixed prefix and original-order replay.
The following fields select the new leaf in the compiler-only fixture.

~~~python
cfg["layout_study"] = "rv-serial-layout-v1"
cfg["order_study"] = dict(version="rv-serial-object-v1",
                          route="serial", domain="synthetic_test",
                          format="ET_REL", target="cmodel")
~~~

The fixture uses the synthetic role selection to fix a layout. That
selection needs the usual checked pool and address budget. Neither
serial projection uses a spare tensor register, a snapshot or a paired
issue. The original-order replay is charged once. Its assigned module
survives only for the duration of this request.

## Producer and consumer

The new native description accepts one assigned TIR module at a time,
its exact serialization, live source calls and complete singleton event
and instruction tables. The flat function must have three distinct
no-alias FP16 buffers of shape 4 by 64, four allocated local tiles, two
Add operations and eight tasks. Every access covers one whole 4 by 32
tile. The original rank is bound through the call span and the emitted
rank through the TIR traversal. The order checker validates all consumers,
register generations, task blocks, operand roles, lifetime intervals and
full drains under the existing conditional stage model.

The static branch emits a fixed wait call after each issue through the
native printer. It cannot take C or a caller-supplied function for that
call. Its own preprocessing condition requires the model macros.
Earlier descriptions retain their unconditional guards and abstract waits.
An independent consumer checks prologue, native byte spans, configuration,
issue, each prefix, wait parameters and the wrapper. The final export
checks the pair against the retained inputs and both allocations. A bad
observation suppresses the new pair while preserving the checked controls.

The result lives only in the mixed diagnostic under **static_objects**.
The compiler creates no build or launch endpoint. Private offline review
can compare relocatable object calls with the two serial task tables.
External calls remain unresolved at this stage. The 24-byte argument
projection uses three eight-byte fields. Observing those accesses does
not imply a runtime size check.

## Evidence boundaries

The two tested serial schedules each preserve eight body waits and a
wrapper wait. The role assignment reserves 256 bytes per lane. Restoring
program order reduced the conditional live peak from 256 to 192 bytes
per lane. These figures describe this graph and allocation only.

The independent host tests require complete input and reference sets,
typed calls in order, disjoint guarded buffers and complete fresh replies.
They separate transport failure from an intact but different result.
A stub result supplies no runtime observation. A controller visible at
an ancestor need not be delegated to a job. Resource coverage, recovery
and actual authorization must be established separately.

Static call shape leaves completion, visibility and descriptor ownership
unknown. SDK_wait_binding remains UNBOUND, H stays zero, SAFE_TO_RUN is
false and no production or board application is enabled.
