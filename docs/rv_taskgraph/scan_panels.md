# Scan reductions and panel waves

These are explicit experiments. Production lowering, ordinary C, the
automatic application policy and the SDK wait binding remain unchanged.

## Scan

Validate the current scalar definitions at every exponential operation,
including the auxiliary shift and arithmetic modes. Register numbers can
change across equivalent schedules. The table reader checks the initial
broadcast against the C descriptor, the allocated table and every
polynomial read up to its final use. Reject unmatched expansions.

For the explicit K16 reduction, give each prepared pair a separate value.
The serial schedule prepares one pair at a time. The alternate schedule
prepares the next pair before consuming the current one. Check both the
actual allocation and the last write reaching each matrix operand. Two
writes to a live destination can invalidate a plan even when the number
of casts, loads and products is exactly right. Each partial is computed in
FP32 and added to a zero-initialized FP32 accumulator in source order.
This loop expansion does not implement the separate external schedule API.

## Panel waves

The native and typed emitters accept a wave size and bounded producer
lookahead. The scope is a single rank and cluster. The wave size bounds
the number of final reduction results grouped before the epilogue. It
does not bound partial sums in a multi-step reduction. Invariants are
emitted before the inner loop. For each wave the independent checker
computes the transitive input sets, all final results and the store frontier.
Reject disagreement, including a changed lookahead that moves a boundary.

A joined output has its own allocation. Each final cast writes its own
subview. A single rectangular transfer consumes the union of the source
regions. Validate the row pitch, source rotation, output ownership and
actual emitted transfer count. Merging physical stores retains their
logical regions. A bundle cannot justify removing other synchronization.

## Comparing costs

Fit host segments and the total separately. Group duplicate physical paths
before fitting, and keep held-out observations disjoint. Use measured
command counts to reject mismatched projected work. The optional service
model tracks dependency stalls, the longest rank and an aggregate transfer
bound under supplied rates. Its bounds depend on port and arbitration
assumptions. Neither a prediction nor static coverage grants release rights.
Check each candidate again after allocation and linking.
