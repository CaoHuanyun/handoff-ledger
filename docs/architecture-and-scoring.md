# Architecture + scoring map

## Architecture

```
ticket ─> Intake ─┐
                  ├─> shared context store (Meko datapack)
runbooks ─> Investigator ─┤   conversations · memory · shared memory
                  │           knowledge · artifacts · decision traces
           Approver ──────┘
                  │
second ticket ─> Intake (hits shared memory: known-pattern)
cold start ────> SecondShift brief (decisions + rejected + memories)
```

Agent contract (the part that must survive swapping in a real LLM):
read shared context first → act → record a `Decision` (choice, evidence,
rejected options with reasons, memories used, confidence) → write back
anything learned, promoting to shared only when it generalises.

## Scoring map (official weights from local备料报告, 2026-12-22)

| Criterion | Weight | How this design earns it | Remaining gap |
|---|---|---|---|
| Meko usage | 30% | All six primitives used in one story; promotion private→shared is a visible beat; decision traces are the product, not a log | Verified end-to-end on self-hosted Meko 1.20261215.0 local 2026-12-23 (run_meko_story.py, counts reconciled); cloud datapack pending upstream #589 |
| Impact / usefulness | 25% | Incident handoff is a real, costly pain; second-occurrence + cold-start brief are measurable wins | Second scenario built (refund precedent); mainline re-measured on local Meko datapack, numbers still synthetic-labelled |
| Technical execution | 20% | Stdlib-only, deterministic, tested invariants, audit JSON/HTML, durable thread-safe snapshot store (atomic save, invariant-checked restore), indexed canonical-key checks (5,000-memory synthetic bench: build ~1.8s vs ~43s before indexing) | LLM agents not integrated (swap seam proven by scripted body, see below) |
| Innovation | 15% | Rejected-options-with-reasons as first-class shared context; audit brief generated from traces alone | Must differentiate from generic "shared memory demo" entries |
| Presentation | 10% | One 4-minute story arc, before/after context-size number | Video script ready with local-Meko beat; recording + public repo pending copy approval |

## Token/context metric (theme 08 flavour, supporting evidence)

Both demos report decision-trace size vs a *measured* raw-replay size:
the raw side is the character count of a deterministically generated
synthetic 40-ticket thread, recomputed every run and labelled synthetic
wherever quoted (main demo ~10,360 vs ~1,82x chars, ~82% less; refund
scenario 10,800 vs 933, 91.4% less). No placeholder constants remain;
re-measure on real Meko data before quoting as a real-world saving.

## Why deterministic agents (not an LLM) at this stage

The product being judged is the context layer, not model quality.
Deterministic agents keep the demo offline, $0, and bit-identical on
every video take, and they make the memory behaviour (private->shared
promotion, known-pattern hit) attributable to the store rather than to
model luck. The agent contract (read shared first -> act -> record
Decision with evidence/rejected -> write back) is the seam where an LLM
body can be swapped in later without changing the trace format.
`model_body.py` proves the seam today: a deterministic scripted body
(labelled not-an-LLM) proposes through the same contract, its trace
has identical keys to a rule agent's, and a body that proposes no
rejected options is refused by the store -- whoever the body is.
