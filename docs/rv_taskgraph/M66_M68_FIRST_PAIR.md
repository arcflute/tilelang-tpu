# M66–M68 · Serial observations and one independent pair

## Observation boundary

A parent can distinguish matching output bits from an accepted run. The
standard-library helper `testing/python/tpu/rv_diagnostic_stream.py` checks
an ordered, independently pinned startup profile. The parent provides
the profile before starting the worker. Only two mapped addresses can
vary. The repeated address and the distance between the two mappings
must agree. This is a test fixture for one configuration.

The launch boundary shares a pipe with diagnostics. A partial line,
unclassified message or duplicate boundary vetoes the grant. The
boundary orders received bytes. Asynchronous messages can still arrive
later. A successor requires the predecessor's complete streams, the
original claim chain, typed host returns, intact frames, bitwise output
and independent evidence of process-tree exit. A numerical match alone
leaves the chain closed.

Three serial model observations on one two-tile input passed those
checks. The earlier series retains its failed diagnostic assessment.
There is no claim about physical overlap, throughput or per-command
completion from host output.

## Compiler-only entry

Start with the no-control P0 role comparison used in
`test_rv_desc_integration.options`. Select both ordered inputs and the
first output, the synthetic spare pool and `rv-order-v2` with route
`compare`. Request `first_pair_study="rv-first-pair-test-v1"`. The
fixture in `testing/python/tpu/test_rv_first_pair_integration.py` uses
the existing two-tile single-core FP16 Add with three non-aliasing
4 × 64 tensors, each split into two complete 4 × 32 tiles. The study
does not request a restored layout, control plan or scope text.

The selected role assignment already contains one independent load and
Add. The new native description
`target.describe.tilelang_rv_first_pair_test_v1` consumes its live IR,
serialization, original events, source calls, route and instruction
table. The register comes from the checked pool and the original
paired load. No second address search is performed. It prints new
test translation units directly from the assigned function. The
[serial route](M63_M65_SERIAL_MODEL.md) and earlier guarded descriptions
retain their own contracts. The ordinary kernel is unchanged.

Read `mixed_preview.first_pair_units`. An observed set binds each
native source and segment record, ordered role versions, physical
leases, complete prefixes and conditional phase checks to the same
request and assignment. A failure withholds the set. The checker reads
the original V2 operation blocks, the allocated uses and every segment
in the new texts. A one-argument abstract wait has no established SDK
postcondition.

| Test form | Prefetch destination | Body waits | Add configuration writes between issues | Build boundary |
|---|---|---:|---:|---|
| S_order | Ordinary load register | 8 | 5 | Existing serial control |
| S_desc | Synthetic spare | 8 | 5 | Serial test source |
| G_late | Same spare | 7 | 5 | Relocatable object only |
| G_pre | Same spare | 7 | 0 | Relocatable object only |

All four use the same issue order and retain the wrapper wait. Only
the third body wait is absent in the grouped cases. The fourth issue
closes a prefix of four logical tasks. Preparing both descriptors
moves three tensor register writes and the saturation and rounding
settings ahead of the load. The total number of explicit writes is
unchanged.

The phase checker distinguishes a read prerequisite from a publication
prerequisite. It models release of sources, visibility, descriptor reuse
and credit return separately under the declared synthetic contract.
A pending load might observe subsequent configuration writes. Conversely,
issuing a prepared load might invalidate state required by the Add.
The physical effects, spare ownership and actual wait guarantees remain
unknown. The compiler exports no loader or launcher. All three new units
carry `SAFE_TO_RUN=false`, `execution_allowed=false`, `H=0` and
`SDK_wait_binding=UNBOUND`.
