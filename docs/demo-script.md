# Demo video script (<5 min) — 72s cut published: https://youtu.be/ZAXPusjomIE ; this is the full live/Final-Demo-Day version

Live Meko wiring is verified on the official self-hosted binary
1.20261215.0 (local, 2026-12-23); say on camera it is self-hosted
local; the Meko Cloud datapack was created 2026-12-25 and per-method
cloud verification passed on 2026-12-27 (orchestrated run). Never present the offline stand-in as
Meko. If asked about the cloud, one honest line: "The cloud datapack
was created on 2026-12-25 once the upstream fault cleared; per-method
cloud verification passed on 2026-12-27 via orchestrated run, and the story you see ran on
self-hosted Meko, labelled local." Deterministic demo = identical
trace every take. Terminal font large; commands below are exact. Run from the repo root
(`app/` in the working tree). Command sequence rehearsed 2026-12-23
11:12 CST without recording: story 7.5s exit 0, --refund 0.6s exit 0,
--html exit 0 (2,556 bytes), --help exit 0
(evidence/2026-12-23-视频命令序预演-1112.txt).
Screen-order note (rehearsal finding): the story prints nothing until
it finishes (~8s), then the brief appears newest-first (ticket-2
known-pattern line first). Narrate the hook over the running command,
then walk the brief top-down as printed — do not narrate beats in
story-chronology order against a screen that shows the reverse.

1. **0:00 Hook (no code yet).** "Three agents solved this outage.
   Ask the fourth one why — it has no idea. Handoff Ledger fixes
   that: every decision, its evidence, and what was rejected, in one
   shared Meko datapack."
2. **0:30 Run the story on Meko.** `MEKO_REST_BASE=http://127.0.0.1:7777/api/v1 MEKO_MCP_URL=http://127.0.0.1:7777/mcp python3 run_meko_story.py`
   While it runs (~8s, no output yet), narrate the cast: intake,
   investigator (runbook from knowledge, root cause with rejected
   rollback/scale-out), approver, second shift. When output lands,
   point at the endpoint line (LOCAL self-hosted), fresh-datapack
   line, and counts before/after (memory 0->4, knowledge 0->3,
   collective 0->1): a real datapack, self-hosted local. Offline
   fallback: `python3 -m handoff_ledger.cli` (labelled stand-in).
3. **1:30 Promotion beat.** Highlight the private-to-shared promotion
   line in the brief. "This is the moment the team learns — private
   memory is owner-scoped until promoted; promotion is the only
   gate into shared context."
4. **2:00 Approval from traces.** Approver read only the decision
   trace, approved; status-post artifact stored with SHA-256.
5. **2:45 Ticket 2.** Same incident, new region: screen shows
   `Second ticket classified as: known-pattern: checkout 5xx`.
   "Never solve it twice."
6. **3:15 Cold start.** The brief on screen was produced by a
   second-shift agent with zero conversation history — decisions,
   evidence, rejected options, from shared context alone.
7. **3:45 Second domain.** `python3 -m handoff_ledger.cli --refund`
   Different domain, same contract: first refund teaches a
   precedent (rejected: require manager approval), second refund
   decided `approved in full (shared precedent)` by a different
   agent. "Not a single-scene toy."
8. **4:20 Numbers + close.** Read the measured line verbatim,
   including "synthetic thread": trace ~1.8k vs raw replay 10,360
   chars (~82% less); refund ~0.9k vs 10,800 (~91.6% less; exact trace chars vary with timestamps — read the screen, not this script). Close:
   "Every agent remembers. Every decision shows its work."
   End card: repo URL + `python3 -m handoff_ledger.cli --help`.

Optional beats if time (live version): third domain
`python3 -m handoff_ledger.cli --access` (similar read-only request
approved with constraints; permanent write/delete escalates —
precedent must not stretch), then `python3 -m handoff_ledger.cli
--eval` (18/18 FP=0 vs naive-keyword 11/18 FP=7; held-out 12/12;
adversarial negation-scope 51/51; synthetic, labelled on screen).

Fallbacks: if a run errors on camera, stop and fix — the CLI asserts
the known-pattern invariant and exits non-zero rather than faking
success; do not edit around a failure. Audit page beat (optional,
if time): `python3 -m handoff_ledger.cli --html > /tmp/audit.html`
then open it — static, escaped, no JS.
