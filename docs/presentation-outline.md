# Handoff Ledger — Presentation outline (ContextCon submission upload)

> Status: rendered as docs/presentation.html (12 slides, print-ready); upload pending submission. Repo public: https://github.com/CaoHuanyun/handoff-ledger ; demo video 72s published: https://youtu.be/ZAXPusjomIE . Public page
> lists demo video (<5 min) + public repo URL + optional documentation;
> whether presentation upload / demo link are also required fields is
> pending the logged-in form readback — both are prepared regardless.
> This outline is the
> presentation; every number below matches the verified local run
> (2026-12-23) and the blind-review facts. Cloud datapack created
> 2026-12-25, per-method cloud verification passed 2026-12-27
> (orchestrated run; verify_live.py direct cloud run not claimed); verified on the official self-hosted Meko binary
> 1.20261215.0, local. 中文对照见每页末行。

1. **Title** — Handoff Ledger: every agent decision shows its work.
   ContextCon theme 07 (Show Your Work). One line: decisions, evidence
   and rejected options live in one shared Meko datapack. Scoring map:
   Meko usage 25% (slide 4) / Impact 15% (slides 6-7) / Technical 25%
   (slide 10) / Innovation 25% (slide 3) / Presentation 10% (deck +
   72s video + 3-minute quickstart).
   中文：标题页——每个 agent 决策都亮出依据，主题 07。
2. **Problem** — Three agents solved the outage; ask the fourth why and
   it has no idea. Handoffs lose the *why*: rejected options and their
   reasons vanish between sessions. 中文：交接丢「为什么」，被否方案不可见。
3. **Mechanism — Innovation (25%)** — Private memory is owner-scoped; promotion is the only
   gate into shared context. Approver reads the decision trace, not the
   chat. Rejected options are first-class shared context.
   中文：私有记忆按属主隔离，晋升是进共享上下文的唯一闸门。
4. **Meko at the core (30%)** — Six primitives in one story:
   conversations, memory, shared (collective) memory, knowledge,
   artifacts, decision traces. Fresh datapack end-to-end: counts
   memory 0->4, knowledge 0->3, collective 0->1; 4 decisions read back;
   1 shared memory read back; 23 budgeted calls. Verified end-to-end on
   self-hosted local Meko 1.20261215.0 (labelled local); cloud
   datapack created 2026-12-25, per-method cloud verification
   passed 2026-12-27 — see Honest boundary.
   中文：六原语一则故事全用上，counts/回读/call 数均为自托管本地版 Meko 实测（标注 local）；云端包已于 2026-12-25 建成、逐方法云验证2026-12-27已通过，见诚实边界页。
5. **The beat** — Ticket 2, new region, same incident:
   `known-pattern: checkout 5xx` from promoted shared memory.
   "Never solve it twice." Cold-start second-shift brief from shared
   context alone, zero conversation history.
   中文：第二票命中共享记忆；冷启动班次只靠共享上下文出 brief。
6. **Second domain (Impact 15%)** — Refund precedent: first refund
   teaches, second decided `approved in full (shared precedent)` by a
   different agent, rejected option visible. Not a single-scene toy.
   中文：退款先例证明非单场景玩具。
7. **Third domain + abstention (Impact 15%)** — Break-glass access:
   read-only precedent approves the similar request with its
   constraints (30 minutes, audit-logged); permanent write/delete
   escalates. Negative transfer guarded (`--access`).
   中文：第三域访问治理，相似批准带约束、不相似弃权升级。
8. **Generalization, measured** — `--eval`: 18-case synthetic suite
   18/18 FP=0, vs naive-keyword baseline 11/18 FP=7 and
   abstain-all 9/18 recall=0; 12-case compositional held-out 12/12;
   36/36 case/noise invariance; 51-case adversarial negation-scope
   set 51/51 (negated exclusions hit, bare exclusions abstain,
   negation never leaks across a clause break). Transparent rule,
   labelled synthetic.
   中文：18例全对零误报，naive基线11/18误报7，held-out 12/12，
   对抗集51/51（否定辖域不跨从句泄漏）。
9. **Numbers, honestly labelled** — Trace ~1.8k vs raw replay 10,360
   chars (~82% less); refund ~0.9k vs 10,800 (~91.6% less). Synthetic
   thread, re-measured every run, exact chars vary with timestamps —
   demo magnitude, not a real-world saving claim.
   中文：数字为合成口径、每跑重测，不冒充真实节省。
10. **Technical (25%)** — 233 offline tests pass, stdlib only, $0 to
   reproduce; CLI asserts the known-pattern invariant and exits
   non-zero rather than faking success; durable store with atomic
   snapshots, tampered snapshot rejected; audit export escaped, no JS.
   中文：233 测、零依赖、失败响亮退出。
11. **Honest boundary** — Self-hosted local Meko verified; Meko
   Cloud datapack created 2026-12-25 after upstream #589 cleared,
   per-method cloud verification passed 2026-12-27, same code path
   env-switchable. Agents are deterministic scripts (model-body
   OpenAI-compatible LLM adapter implemented + fake-transport
   tested, live run pending API key). Two upstream gaps disclosed:
   semantic search miss worked around via readback merge; no artifact
   list tool in MCP — datapack-side artifact index implemented and
   unit-tested cross-session, live re-verification pending.
   中文：本地版实证；云端包已于 2026-12-25 建成（#589 已解除），逐方法云验证2026-12-27已通过；LLM适配器已实现待key真跑、两个上游缺口披露。
12. **Close — Presentation (10%)** — Every agent remembers. Every decision shows its work.
    Repo URL + `python3 -m handoff_ledger.cli --help` (3-minute judge
    quickstart with expected output in README).
    中文：收尾+仓链接+评委快速上手命令。
