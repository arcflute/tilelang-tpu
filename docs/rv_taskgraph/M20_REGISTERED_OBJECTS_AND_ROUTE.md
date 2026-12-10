# M20: registered objects and the pipeline route

The configuration-hoist result remains B: no native H candidate is generated.
The bounded static review distinguished an internally owned pointer slot from
the externally registered vector and its element storage. Construction,
decoration, refresh and destruction preserve different ownership relationships;
ownership of the slot does not establish the lifetime or non-aliasing of its
pointee. The selected entry's external destination binding remains unproved.

The three complete commutation obligations remain UNKNOWN: auxiliary-wait
non-interference, stable configuration ownership, and preservation of automatic
dependency inputs. No actual SDK conflict was established. Existing providers,
native emission, ordinary C and execution permissions are unchanged.

## H and the main pipeline work

H moves same-iteration store configuration before the load completion wait. It
retains the store issue position and every data/exit wait, so it does not create
overlap or supply multi-engine scheduling capabilities. It is an independent
local optimization. The current native Copy emitter bundles descriptors with
issue; splitting that interface is necessary for H, but H itself is not an
algorithmic prerequisite for every pipeline design.

| Direction | Existing mechanisms to reuse | Remaining requirements |
|---|---|---|
| H | Configuration proposal/checker, loop control, C observation | Exact configuration/wait commutation, metadata definitions and selected-entry effects |
| Schedule bundled configure/issue units | Finite proposals, lifecycle/resource checks, mapping | In-flight configuration use, data completion/visibility, real storage versions, queue capacity and implicit effects |
| Stable or independent configuration bindings | Configuration identities and resource/mapping structures | Actual configuration resources, ownership and independence; data/queue/effect obligations still apply |
| Offline native-constraint integration | Existing finite proposals, mapping and body-wait analysis | Connect proposed bindings to actual allocations/configuration uses while preserving explicit unknowns |

**Recommendation: pause H as a project-wide gate and prioritize the last row.**
The existing mapping preview consumes the analysis plan; it does not yet provide
the integration that examines each asynchronous proposal against actual native
bindings. Extend that consumer narrowly, retaining its existing rejection of
addresses absent from observed C. Do not build another scheduler or mapping
framework.

Start with the existing finite Copy and simultaneously live local-buffer
fixtures. Distinguish an observed allocation from a proposal that requires a new
IR allocation. A proposed address or version is not evidence that the native
allocator created it. Keep configuration and issue adjacent for this analysis;
check shared descriptors independently of data separation. Preserve the original
serial domain and default C fallback.

Real contracts may still yield no admissible asynchronous proposal. Explicit
synthetic projections can exercise the mechanism but cannot authorize real
lowering. This work can proceed offline without H while leaving unknown effects
and resource facts unresolved. Applying concurrent schedules would still require
those facts, actual storage/configuration realization and independent C checks.
Copy load/store API names alone do not prove separate physical engines.

## Validation and limits

Four new private standard-library test methods passed 28 checks on saved real
inputs. They verify refusal of unsupported registration/lifetime claims,
generation invalidation and INVALID precedence; they are not SDK ownership
proofs. A private static-call locator was corrected for a prefixed PLT entry and
independently checked against two saved direct-call sites. Search misses remain
insufficient to prove non-reachability.

Identity-matched historical validation was reused: 17 unit methods and four
real IR/C cases. Twelve literal R/C0/C1 comparisons were rechecked against their
separate historical baselines. There was no new IR/C generation or CPU native
build. C0 retains 3/5/11/17 waits for N=1/2/5/8; its modeled Copy peak of one is
not a bound on all model background work.

Full kernel and host validity remain unclosed. Board execution, automatic
application and new execution authorization remain disabled. SDK builds,
SDK/runtime execution, model/device execution, device queries and profiling were
all zero. This batch contributes static conclusions, validation and a bounded
implementation recommendation, not a new pipeline lowering or performance
result.
