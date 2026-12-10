# M21: bounded candidates and observed RV bindings

The existing compiler-only combination now consumes every bounded asynchronous
proposal through the existing independent plan and mapping checks:

```python
rv_taskgraph="explain"
rv_plan_preview="async_bounded"
rv_mapping_preview="describe"
```

`mapping_preview.mapping` and `.check` retain their original-plan meaning.
`mapping_preview.candidate_mappings` adds ordered results for each proposal. This
is Python compiler diagnostic integration; it does not change IR, ordinary C,
native allocation, configuration placement, or execution permissions.

## What a result means

| Field | Meaning |
|---|---|
| `plan_check` | Fresh independent validation against the original program, contract and resource context |
| `mapping` / `mapping_check` | Existing non-executable event description and independent strict check |
| `implementation_match` | Whether the current control C implements the claimed structure/binding; separate from plan legality |
| `binding_comparison` | Task/origin/iteration, logical access, proposed allocation/version, observed native object, actual C operand, configuration uses and waits |

Proposal receipts bind current input fingerprints, index, strategy and plan.
They detect stale or mixed bundles, but are not semantic certificates. Cached
`verification` and `retention` fields are not used. Refreshing a receipt cannot
bypass independent value, lifecycle, scope or mapping checks. Failure of one
candidate preserves other candidate results; diagnostic exceptions retain the
ordinary C fallback. Existing task, candidate, event and search limits remain.

The checks still reject `candidate_address_not_in_actual_C` and
`mapped_issue_order_not_actual_C`. These reject a claim about the supplied C;
they do not establish that every schedule with different addresses/order is
algorithmically illegal. The new integration also exposed and repaired a
reverse-comparison gap: a mapping that omits the actual wrapper wait or changes
the configure/issue sequence is now explicitly rejected.

Binding comparison uses allocation ownership, iteration, version and complete
native metadata, not just address numbers. Matching another object's address
does not supply a buffer. Conservative per-lane envelopes remain conservative;
their intersection alone is not promoted to a definite data conflict. A numeric
address proposed by first-fit is not an allocation performed by the backend.

## Actual and synthetic cases

Real N=2 Copy and two simultaneously live local buffers each produce one
original-order control proposal. Both retain UNKNOWN target semantics; no
admissible real asynchronous candidate is generated. The real planner's
`per_operation_wait` strategy retains the original observed requests. It must
not be confused with the separate M8 full-wait C0 artifact.

Explicit test projections generate three candidates each, including the control.
With synthetic issue-time configuration capture and two command credits, the
automatic N=2 proposal reorders issues and requests a second local version at
an address absent from the original allocation. The two-live-local proposal
uses its existing separated addresses but changes wait placement. Shared
configuration remains a separate obligation: without synthetic capture, these
cases serialize. Both asynchronous strategies happen to produce the same plan
in the capture-enabled cases.

Synthetic mapping stays synthetic. Its comparison with the original C does not
become a real mapping admission. The test artifacts retain the real program,
contract and context, the projected inputs and every changed field, including
alias assumptions, envelope precision, effects, rights and resource limits.
No projection runs as a fallback from real compilation.

## Validation and next unit

Final validation passed 82 unit methods (8 new, 74 existing), two newly compiled
main IR cases, 20 integration negatives/fallback checks and 12 independent
literal R/C0/C1 comparisons for N=1/2/5/8. The M10 two-live-local diagnostic also
passes. C0 retains 3/5/11/17 waits and a modeled Copy peak of one; this is not a
claim about all model background work. A failing review-stage exit-wait case
and its correction are retained in private evidence. A portable saved-input
replay reproduces all 14 candidate results using source snapshots and no
compiler or SDK binaries.

The next bounded unit should define and check the correspondence between a
proposed local version and a real IR allocation/use identity, beginning with
the second iteration of Copy. Keep it offline until a genuine IR/native
allocation supplies the requested storage. Do not reopen H as a universal
prerequisite. Actual asynchronous application still requires applicable
configuration capture/reuse, completion/visibility, effects, reserved storage
and command-credit contracts, plus backend event lowering and independent C
validation.

Applied candidates, native builds, SDK builds, runtime/model/device execution,
queries and profiling are all zero. H remains paused. No concurrent C, pipeline
application, performance result or board guarantee is introduced.
