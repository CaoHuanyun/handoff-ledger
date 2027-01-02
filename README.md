# Handoff Ledger

## In one minute

- **What**: multi-agent handoffs that keep the *why* — every decision is
  stored in one shared Meko datapack with its evidence and the options
  rejected, so the next agent (or shift, or auditor) never re-asks or
  replays the raw chat.
- **Proof**: second occurrence of the same incident is classified
  instantly from promoted shared memory (`known-pattern: checkout 5xx`);
  a cold-start second-shift brief is built from shared context alone.
  Verified end-to-end on self-hosted Meko 1.20261215.0 (**local,
  labelled**) and per-method on Meko Cloud (2026-12-27, counts
  reconciled).
- **Try it**: watch the 72s walkthrough https://youtu.be/ZAXPusjomIE, then
  `python3 -m handoff_ledger.cli` (no install, no key, $0 USD; expect
  `Decisions recorded: 4` and `known-pattern: checkout 5xx`).
- **Honest limits**: demo agents are deterministic scripts (not an LLM;
  adapter live run pending an API key), the raw-replay baseline is a
  labelled synthetic thread, and the cloud datapack passed per-method verification on
  2026-12-27 (orchestrated run; verify_live.py itself not yet run
  directly against the cloud endpoint).

![Handoff Ledger architecture: intake, investigator and approver share one governed Meko datapack; promotion is the single gate from private to shared memory](docs/architecture.svg)

**ContextCon: Remember Everything** (Yugabyte / Meko, via HackerEarth) —
theme 07, *Show Your Work* (best auditability), also aimed at the
*Best use of shared memory* award. Status: **registered; not yet
submitted.** The full story runs end-to-end on a real Meko datapack:
the official open-source self-hosted Meko 1.20261215.0 (Apache-2.0,
127.0.0.1:7777, labelled **local, not cloud**) verified 2026-12-23 —
per-method (add/search memory, add/search knowledge, artifact_put,
record_decision/decisions, promote/shared, counts reconciled) and
the mainline story (intake -> investigator -> approver -> second
ticket `known-pattern` from shared memory -> cold-start brief;
fresh datapack counts memory 0->4, knowledge 0->3, collective 0->1;
see `run_meko_story.py`). The Meko Cloud datapack `handoff-ledger`
was created on 2026-12-25 after the upstream creation fault
(yugabyte/meko#589) cleared; per-method cloud verification passed on 2026-12-27 —
same code, env-switchable endpoint.

## The problem

Multi-agent systems forget *why*. When the next agent (or the next
shift, or an auditor) picks up a case, it either re-asks everything or
replays a huge raw conversation — expensive, and it still cannot see
which options were rejected or on what evidence.

## What it does

Three agents share one context store (a Meko datapack in production):

1. **Intake** classifies an incident ticket, checking shared memory first.
2. **Investigator** consults runbook knowledge, records a root-cause
   decision with evidence and rejected alternatives, and promotes what
   it learned from private to **shared memory**.
Private memory is owner-scoped: only its source agent can recall it
until it is promoted; anonymous/other-agent search sees shared memory
only. Promotion is the single gate into shared context.

3. **Approver** reviews the prior decision trace — not the chat log —
   approves, and stores the status post as an artifact.

Then the payoff: a second occurrence of the same incident is classified
instantly from shared memory ("never solve it twice"), and a cold-start
**second-shift agent** produces a full handoff brief — every decision,
its evidence, and what was rejected and why — from shared context alone.

## How Meko is used (all primitives, by design)

| Meko primitive | Where |
|---|---|
| Conversations | ticket intake + agent exchanges per case |
| Memory / learning | investigator's learned pattern |
| Shared memory | promotion step; second ticket + second shift read it |
| Knowledge | seeded runbooks searched during investigation |
| Artifacts | approved status post, stored with SHA-256 |
| Decision tracing | every agent records choice + evidence + rejected options + confidence |
| Postgres-in-context | datapack is the single governed store for all of the above |

**Watch first (72s):** https://youtu.be/ZAXPusjomIE — subtitled walkthrough (local Meko run,
labelled; cloud datapack created 2026-12-25, per-method cloud verification passed 2026-12-27).
Then reproduce it below.

## Judge quickstart (3 minutes) — this repo is the Demo Link

Demo Link (submission field): https://github.com/CaoHuanyun/handoff-ledger
— a runnable demo, not a hosted page: clone and run the commands
below, no install, no key, $0 USD. Expected output is stated per
mode so a judge can verify in 3 minutes.

Repo root is this directory (the folder containing this README);
run from there — no install, no dependencies, Python 3 stdlib only.

```sh
python3 -m handoff_ledger.cli --help   # modes + what to expect
python3 -m handoff_ledger.cli          # the story, ~1 second
python3 -m handoff_ledger.cli --html > /tmp/audit.html  # audit page
python3 -m handoff_ledger.cli --refund  # 2nd domain: refund precedent
python3 -m handoff_ledger.cli --access  # 3rd domain: break-glass access
python3 -m handoff_ledger.cli --eval    # generalization suite (synthetic)
```

A correct run prints `Decisions recorded: 4`, a brief listing each
decision with its evidence and rejected options, then:

```
Second ticket classified as: known-pattern: checkout 5xx
Context to reload: trace 18xx chars vs measured raw replay 10360 chars (82.x% less; synthetic thread, see note)
```

(trace chars vary slightly with timestamps; the raw side is measured
every run, never hard-coded.) If the second ticket does not say
`known-pattern`, shared memory is broken — the CLI asserts this and
exits non-zero rather than presenting a broken story as success.
`--refund` must print `Decisions recorded: 2` and end with
`approved in full (shared precedent)` — the same promotion gate in a
second domain, decided by a different agent from shared memory alone.
`--access` (third domain, break-glass access governance) must print
`Decisions recorded: 3`: the similar read-only request is approved
with the precedent's constraints (30 minutes, audit-logged), while
permanent write/delete access escalates — the precedent must not
stretch (negative-transfer guard). `--eval` runs an 18-case
synthetic generalization suite over promoted shared precedents
(9 paraphrases that should hit + 9 near-misses that must abstain;
measured per run, currently 18/18 with FP=0 on the suite, vs a
naive-keyword baseline at 11/18 with FP=7 (plain keyword recall
stretches precedents onto near-misses) and an abstain-all/no-memory
baseline at 9/18 recall=0; plus a 12-case compositional held-out
set (12/12, FP=0, incl. negation guard), a 51-case adversarial set
(51/51: negated exclusions like "not permanent"/"no fraud involved"/
"not in any way permanent"/"fraud-free" state the precedent's scope
and still hit, bare exclusions still abstain, negation never leaks
across a clause break onto an exclusion, dash variants do not
flip a verdict) and 36/36 case/noise
invariance — a transparent term-group + exclusion + negation rule,
not a real-world accuracy claim).

## Where each scoring criterion is visible / 评审项在哪里看

| Criterion (weight) | See it in | 中文对照 |
|---|---|---|
| Meko usage (30%) | Primitive table above; promotion beat in the brief; `run_meko_story.py` end-to-end on self-hosted Meko 1.20261215.0 (local, labelled; cloud datapack created 2026-12-25, per-method cloud verification passed 2026-12-27) | 上表原语映射；brief 中的 private→shared 晋升；本地版端到端真跑（标注 local）；云端包已建成、逐方法云验证2026-12-27已通过 |
| Impact / usefulness (25%) | Second ticket `known-pattern` + `--refund` shared-precedent + `--access` abstention on dissimilar request + `--eval` 18-case generalization suite with naive/abstain baselines + 12 held-out + measured trace-vs-raw numbers | 第二票命中共享记忆 + 退款先例 + 访问场景不相似弃权 + 18例泛化套件+基线对比+12例held-out + 实测轨迹/原始回放对比 |
| Technical execution (20%) | `python3 -m unittest discover -s tests` (stdlib only, offline); `--json`/`--html` audit exports; durable thread-safe snapshot store + synthetic scale bench (`python3 bench.py`) | 离线零依赖测试全套；JSON/HTML 审计导出；持久化并发快照存储+合成规模 bench |
| Innovation (15%) | Rejected options with reasons are first-class shared context in every brief line | 被否方案及理由是一等共享上下文，每行 brief 可见 |
| Presentation (10%) | This 3-minute quickstart with expected output; `docs/demo-script.md` (<5 min); `docs/presentation.html` (12-slide presentation, print-ready) + `docs/presentation-outline.md`; `docs/architecture.svg` one-page diagram | 本页 3 分钟快速上手含预期输出；演示脚本 <5 分钟；一页架构图 |

## Real vs synthetic vs pending

| Layer | State |
|---|---|
| Agents, promotion gate, decision traces, audit JSON/HTML | Real, running locally, covered by the test suite |
| Raw-replay baseline (10,360 chars) | Synthetic 40-ticket thread, generated and measured every run, labelled synthetic wherever quoted |
| Meko datapack (production store) | **Verified end-to-end on self-hosted Meko 1.20261215.0 (local, 2026-12-23)**: per-method verification + mainline story in a fresh datapack (second ticket `known-pattern` from promoted shared memory, 4 decisions read back, counts memory 0->4 / knowledge 0->3 / collective 0->1, 23 budgeted calls). Two upstream gaps found and handled honestly: semantic `memory_search` alone missed the promoted pattern (records ride as JSON), so recall merges search hits with `memory_get_all` readback and applies visibility/term rules client-side; MCP has no artifact list tool, so `add_artifact` also writes an artifact-index record into the datapack and `artifacts()` lists by reading that index back — cross-session server state, unit-tested with a fake MCP client (`tests/test_artifact_index.py`); live re-verification pending the cloud verification run / local restart, and the index adds +1 memory record per artifact to datapack counts. **Cloud datapack created 2026-12-25** (upstream #589 cleared); per-method cloud verification passed 2026-12-27 via orchestrated connector run (counts memory2/knowledge1/learnings2/collective1); verify_live.py direct cloud run still pending and not claimed |
| LLM agent bodies | Adapter implemented, live run pending an API key: `OpenAICompatibleBody` (stdlib urllib, env `LLM_BASE_URL`/`LLM_MODEL`/`LLM_API_KEY`, strict-JSON reply, malformed replies refused with nothing recorded) exercised offline via fake transport in tests; demo agents remain deterministic scripts (labelled not-an-LLM) so judges reproduce at $0 USD offline |
| Local durability / concurrency | Real: `DurableMemoryStore` (thread-safe, atomic JSON snapshot, restore replays through live-write invariants; tampered snapshots refused). Synthetic bench: 5,000 shared memories, build/recall/snapshot timings printed per run and vary by machine load (`python3 bench.py --help` for usage, `python3 bench.py` to run; labelled synthetic, not a production claim) |

## Run it (offline, $0, no dependencies)

```sh
python3 -m handoff_ledger.cli          # human-readable brief
python3 -m handoff_ledger.cli --json   # full audit export
python3 -m handoff_ledger.cli --html   # static audit page (escaped, no JS)
python3 -m handoff_ledger.cli --refund # second scenario (refund precedent)
python3 -m handoff_ledger.cli --access # third scenario (break-glass access)
python3 -m handoff_ledger.cli --eval   # generalization suite (synthetic)
python3 -m unittest discover -s tests -v
```

The offline demo runs against `LocalMemoryStore`, an in-process
stand-in with the same semantics. The same story on a real Meko
datapack (self-hosted local, or Meko Cloud — datapack created 2026-12-25):

```sh
MEKO_REST_BASE=http://127.0.0.1:7777/api/v1 \
MEKO_MCP_URL=http://127.0.0.1:7777/mcp \
python3 run_meko_story.py   # fresh datapack, asserts known-pattern
python3 verify_live.py      # per-method check + counts reconciliation
```

233 tests pass offline (`python3 -m unittest discover -s tests`).

## Layout

- `handoff_ledger/models.py` — records mapped 1:1 to datapack primitives
- `handoff_ledger/memory_store.py` — context-layer protocol, local store, Meko adapter
- `handoff_ledger/agents.py` — intake / investigator / approver / second-shift
- `handoff_ledger/cli.py` — runnable demo story + audit export
- `handoff_ledger/audit.py` — static HTML audit page renderer
- `handoff_ledger/scenarios.py` — refund + access scenarios, generalization eval
- `handoff_ledger/durable.py` — thread-safe store + atomic snapshot/restore
- `handoff_ledger/model_body.py` — LLM-body seam: scripted body + OpenAI-compatible adapter (fake-transport tested, live pending key)
- `handoff_ledger/meko_adapter.py` — Meko codec + quota budget + transport seam
- `handoff_ledger/meko_live.py` — REST/MCP live client (env-switchable local/cloud)
- `run_meko_story.py` / `verify_live.py` — end-to-end story / per-method verification on a real datapack
- `bench.py` — synthetic scale bench (5,000 memories, labelled synthetic)
- `docs/` — architecture, scoring map, <5-minute demo script, presentation.html (12 slides)
