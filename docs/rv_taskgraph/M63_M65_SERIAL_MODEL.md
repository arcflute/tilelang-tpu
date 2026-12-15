# M63–M65 · Serial model test sources

The compiler can describe two serial translation units for a controlled
numerical comparison on BM1690E / SG2260E RV. The supported input is
a single-core FP16 Add on two complete 4 × 32 tiles of three independent
4 × 64 tensors. The ordinary kernel, protected previews, V2/V3 and
[static object inspection](M60_M62_SERIAL_OBJECTS.md) keep their contracts.

## Request and evidence

Start with the P0 no-control role comparison for both inputs and the
first output. Keep the original load reference and prefix checks. Use
the following fields only in a compiler-only fixture.

~~~python
cfg["layout_study"] = "rv-serial-layout-v1"
cfg["order_study"] = dict(version="rv-serial-model-unit-v1",
                          route="serial", domain="synthetic_test",
                          target="cmodel", format="TEST_SOURCE")
~~~

Read `mixed_preview.model_test_units` in the diagnostic. An observed
pair contains source, allocation identities, native events and checked
per-task records. The dedicated native description
`target.describe.tilelang_rv_serial_model_test_v1` takes live assigned
IR, its serialization, source calls, headers and ordered events. It uses
the serial code generator directly. The registration fixes the model-test
guard. Independent inspection checks the exact guard, task packets, eight
body waits, final wrapper and full binding to the two allocation images.
A mismatched packet invalidates the pair. Earlier diagnostic results
and the ordinary return remain available.

The compiler supplies no loader or launch function. The test source
still carries `SAFE_TO_RUN=false`, `execution_allowed=false`,
`SDK_wait_binding=UNBOUND` and `H=0`. Separate build and observation
controls apply outside the compiler.

## What changes

| Case | Next left load | Conditional peak B/lane | Reserved B/lane |
|---|---|---:|---:|
| S_layout | After the first store | 192 | 256 |
| S_order | Before the first Add | 256 | 256 |

The two checked schedules keep the same four role slots and move
the whole load block, including its wait. The earlier load keeps an
additional tile live. Reusing the first left slot for the next left
load and its consumer is safe in the original serial order under full
waits. In the prefetched order this clobbers a live operand. The CPU
test checks source labels separately because exchanging the two Add
inputs can preserve the result. The looped three-slot reference also
changes storage and code shape.

## Reproduction boundaries

Use `test_rv_serial_model_integration.py` with the compiler-only harness
to collect the new pair, inject a missing wait and check same-process
recovery. `test_rv_serial_model_units.py` runs without a vendor library.
It also checks that a matching numerical observation cannot clear
missing diagnostics, a reported failure or incomplete cleanup.

A fixed-input CPU model comparison yielded identical host bits across
the three serial forms. Diagnostics reported thread naming failures.
The supervisor did not stop the sequence on that diagnostic. The
subsequent offline review rejects the first case under the strict exit
criterion. Numerical agreement is limited to this input. It supplies no
general wait guarantee, ownership of spare descriptors, evidence of
engine overlap, board result or performance claim.
