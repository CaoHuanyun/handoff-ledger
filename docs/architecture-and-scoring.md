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

## Scoring map (official weights, corrected 2026-12-27: Innovation 25% / Technical 25% / Meko 25% / Impact 15% / Presentation 10%)

| Criterion | Weight | How this design earns it | Remaining gap |
|---|---|---|---|
| Meko usage | 25% | All six primitives used in one story; promotion private→shared is a visible beat; decision traces are the product, not a log | Verified end-to-end on self-hosted Meko 1.20261215.0 local 2026-12-23 (run_meko_story.py, counts reconciled); cloud datapack created 2026-12-25, per-method cloud verification passed 2026-12-27 (orchestrated run; verify_live.py direct cloud run not claimed) |
| Impact / usefulness | 15% | Incident handoff is a real, costly pain; second-occurrence + cold-start brief are measurable wins; three domains (incident/refund/access) + abstention on dissimilar precedents + measured generalization eval with naive/abstain baselines | No real user/ticket data yet; numbers synthetic-labelled; eval suite hand-written (same author) |
| Technical execution | 25% | Stdlib-only, deterministic, tested invariants, audit JSON/HTML, durable thread-safe snapshot store (atomic save, invariant-checked restore), indexed canonical-key checks (5,000-memory synthetic bench: build ~1.8s vs ~43s before indexing) | LLM adapter implemented (fake-transport tested), live run pending API key; demo bodies deterministic |
| Innovation | 25% | Rejected-options-with-reasons as first-class shared context; audit brief generated from traces alone | Must differentiate from generic "shared memory demo" entries |
| Presentation | 10% | One story arc, before/after context-size number, 12-slide presentation (docs/presentation.html), 3-minute judge quickstart with expected output | 72s demo video published (https://youtu.be/ZAXPusjomIE); public repo live, 233 tests, Apache-2.0 LICENSE |

## Token/context metric (theme 08 flavour, supporting evidence)

Both demos report decision-trace size vs a *measured* raw-replay size:
the raw side is the character count of a deterministically generated
synthetic 40-ticket thread, recomputed every run and labelled synthetic
wherever quoted (main demo ~10,360 vs ~1,82x chars, ~82% less; refund
scenario 10,800 vs ~909, ~91.6% less; access scenario 8,840 vs ~1,752, ~80.2% less). No placeholder constants remain;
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
(labelled not-an-LLM) proposes through the same contract, and
`OpenAICompatibleBody` implements the real adapter (env-configured,
strict-JSON reply, malformed replies refused with nothing recorded),
exercised offline via fake transport; a live model run needs an API
key and is not claimed until it happens. A body that proposes no
rejected options is refused by the store -- whoever the body is.
