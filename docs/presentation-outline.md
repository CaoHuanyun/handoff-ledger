# Handoff Ledger — Presentation outline (ContextCon submission upload)

> Status: rendered as docs/presentation.html (10 slides, print-ready); upload pending submission. Repo public: https://github.com/CaoHuanyun/handoff-ledger ; demo video 72s recorded, upload URL pending. HackerEarth submission guide
> requires: demo video (<5 min) + **presentation upload** + demo link +
> public repo URL (documentation optional). This outline is the
> presentation; every number below matches the verified local run
> (2026-12-23) and the 74/100 blind-review facts. No cloud claim:
> Meko Cloud datapack creation is down upstream (#589); verified on the
> official self-hosted Meko binary 1.20261215.0, local. 中文对照见每页末行。

1. **Title** — Handoff Ledger: every agent decision shows its work.
   ContextCon theme 07 (Show Your Work). One line: decisions, evidence
   and rejected options live in one shared Meko datapack.
   中文：标题页——每个 agent 决策都亮出依据，主题 07。
2. **Problem** — Three agents solved the outage; ask the fourth why and
   it has no idea. Handoffs lose the *why*: rejected options and their
   reasons vanish between sessions. 中文：交接丢「为什么」，被否方案不可见。
3. **Mechanism** — Private memory is owner-scoped; promotion is the only
   gate into shared context. Approver reads the decision trace, not the
   chat. Rejected options are first-class shared context.
   中文：私有记忆按属主隔离，晋升是进共享上下文的唯一闸门。
4. **Meko at the core (30%)** — Six primitives in one story:
   conversations, memory, shared (collective) memory, knowledge,
   artifacts, decision traces. Fresh datapack end-to-end: counts
   memory 0->4, knowledge 0->3, collective 0->1; 4 decisions read back;
   1 shared memory read back; 23 budgeted calls.
   中文：六原语一则故事全用上，counts/回读/call 数均为实测。
5. **The beat** — Ticket 2, new region, same incident:
   `known-pattern: checkout 5xx` from promoted shared memory.
   "Never solve it twice." Cold-start second-shift brief from shared
   context alone, zero conversation history.
   中文：第二票命中共享记忆；冷启动班次只靠共享上下文出 brief。
6. **Second domain (Impact 25%)** — Refund precedent: first refund
   teaches, second decided `approved in full (shared precedent)` by a
   different agent, rejected option visible. Not a single-scene toy.
   中文：退款先例证明非单场景玩具。
7. **Numbers, honestly labelled** — Trace ~1.8k vs raw replay 10,360
   chars (~82% less); refund ~0.9k vs 10,800 (~91.6% less). Synthetic
   thread, re-measured every run, exact chars vary with timestamps —
   demo magnitude, not a real-world saving claim.
   中文：数字为合成口径、每跑重测，不冒充真实节省。
8. **Technical (20%)** — 203 offline tests pass, stdlib only, $0 to
   reproduce; CLI asserts the known-pattern invariant and exits
   non-zero rather than faking success; durable store with atomic
   snapshots, tampered snapshot rejected; audit export escaped, no JS.
   中文：203 测、零依赖、失败响亮退出。
9. **Honest boundary** — Self-hosted local Meko verified; cloud
   datapack creation down upstream (#589), retried daily, same code
   path env-switchable. Agents are deterministic scripts (model-body
   seam proven, LLM not integrated). Two upstream gaps disclosed:
   semantic search miss worked around via readback merge; no
   cross-session artifact list in MCP.
   中文：本地版实证、云端故障如实、LLM 未集成、两个上游缺口披露。
10. **Close** — Every agent remembers. Every decision shows its work.
    Repo URL + `python3 -m handoff_ledger.cli --help` (3-minute judge
    quickstart with expected output in README).
    中文：收尾+仓链接+评委快速上手命令。
