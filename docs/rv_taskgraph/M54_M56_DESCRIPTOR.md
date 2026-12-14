# A serial descriptor comparison on the RV path

This extension is an opt-in compiler diagnostic for the single-core,
full 4 × 32 FP16 Copy/Add subset. It shares the checked role allocation
and the P0 task graph from the [ordered studies](M51_M53_ORDER.md).
The existing v1 grammar and the ordinary result stay unchanged.

## Request

The compiler-only fixture in
`testing/python/tpu/test_rv_desc_integration.py` builds a complete request.
It uses `order_study.version = "rv-order-v2"` and
`domain = "synthetic_test"`. Omit both snapshot options. The original
planning problem still requires two credits, one per class, and one
available synthetic local TR. The serial projection uses one credit.
No spare or no eligible independent pair means no descriptor comparison.

| Route | Additional output | Explicit assumptions |
| --- | --- | --- |
| `descriptor` | S_desc alongside the existing references | All six keys of `rv_order_check.SERIAL_GUARDS` |
| `compare` | S_desc and the existing G_pre | All eight keys of `rv_order_check.GUARDS` |

The serial assumptions cover prior drain, exclusive descriptors, stable
views, acceptance and progress, visibility and release, and credit return.
The preconfigured study additionally assumes independent numeric state
and preservation of the prepared configuration across the first issue.
Each flag specifies a conditional model. Real ownership, helper effects
and reentrancy remain open questions.

## Native and independent checks

`target.describe.tilelang_rv_serial_descriptor_v1` accepts the assigned
module, its original serialization, bound V2 events, source nodes, a
versioned header and per-issue rows. The existing native shadow checks
bind the pool and ordinal to the source span. C++ selects the first
original paired load, retains its assigned TR and emits it immediately.
The deferred-issue rank remains unset. Later prefetches use the serial ABI.
Each issue advances a fresh full-prefix marker. All new text has the
unconditional rejection guard and no build or launch interface.

The independent consumer decodes the assigned IR, physical descriptors,
ordered operands, offsets, source ranges and every wait. It checks the
new receipt against the original role inputs and the independent phase
counts. The serial state model compares the full projected assignment,
including later registers, before traversing the existing transitions.
Releasing the TR leaves the prefetched value live until its consumers
release it. One accepted output requires a completed drain and a matching
independent traversal. Truncation cannot attest safety.

## Comparisons

| Pair | Permitted structural difference |
| --- | --- |
| S_ref to S_order | Multiple changes include loop expansion, order, slots and wait representation. |
| S_order to S_desc | Exactly the destination TR argument and the matching DMA issue argument. |
| S_desc to the single-pair role V2 (G_late) | One fewer completion boundary in the abstract prefix projection. |
| G_late to G_pre | Five arithmetic configuration writes move ahead of the DMA issue. |

The last two rows require exactly one paired group in V2. The comparison
preserves view initialization, ordered issue arguments and wrapper bytes.
It checks the one-argument V2 marker and three-argument diagnostic marker
separately before comparing their logical prefixes. G_late is a read-only
interpretation of an existing text. The two marker forms have no established
SDK equivalence. No action moves across a prior wait.

An offline fault test can change a descriptor after the DMA captures its
arguments. Later configuration can repair this injected fault, whereas
preconfiguration can leave a wrong operand for the Add. Ordered source
tags also detect swapped operands that give identical finite sums.
These are sensitivity checks. They establish neither implicit writes nor
a timing advantage. The SDK wait remains unbound. Real execution, H,
automatic application and production scheduling remain disabled.
