"""End-to-end story on a real Meko datapack (local self-hosted or cloud).

Runs the full demo story -- seed runbook knowledge -> intake ->
investigator (promotes learned pattern private->shared) -> approver
(artifact) -> second ticket classified from shared memory ->
cold-start second-shift brief -- against MekoAdapterStore over the
live transport, in a FRESH datapack so counts/decisions are exact.
Prints readback evidence: datapack counts before/after, decisions,
shared memories, second-ticket choice. Asserts known-pattern.

Local self-hosted (official Apache-2.0 binary; Meko Cloud datapack
created 2026-12-25, per-method cloud verification pending):
  MEKO_REST_BASE=http://127.0.0.1:7777/api/v1 \
  MEKO_MCP_URL=http://127.0.0.1:7777/mcp \
  python3 run_meko_story.py
Report local runs as local, never as cloud.
"""
import json
import sys
import time

from handoff_ledger.agents import (RUNBOOK, ApproverAgent, IntakeAgent,
                                   InvestigatorAgent, SecondShiftAgent)
from handoff_ledger.meko_adapter import MekoAdapterStore, QuotaBudget
from handoff_ledger.meko_live import (MCP_URL, REST_BASE,
                                       LiveMekoTransport, MekoLiveClient,
                                       endpoint_scope,
                                       redacted_endpoint_url)
from handoff_ledger.models import KnowledgeDoc


USAGE = """usage: python3 run_meko_story.py [--help]

End-to-end story on a REAL Meko datapack (local self-hosted or cloud,
per MEKO_REST_BASE/MEKO_MCP_URL): creates a FRESH datapack and spends
free-tier calls. No arguments runs it; --help/-h prints this text and
touches nothing.
"""


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    # --help must not create a datapack or spend quota; a typo must
    # fail loudly instead of starting a live run.
    if args in (["--help"], ["-h"]):
        print(USAGE, end="")
        return 0
    if args:
        print("usage: python3 run_meko_story.py [--help]", file=sys.stderr)
        return 2
    scope = endpoint_scope(REST_BASE, MCP_URL)
    print(f"endpoint: REST {redacted_endpoint_url(REST_BASE)} "
          f"| MCP {redacted_endpoint_url(MCP_URL)} "
          f"({'LOCAL self-hosted' if scope == 'local' else scope.upper()})")
    if scope == "mixed":
        # Datapack creation (REST) and memory ops (MCP) would hit
        # different backends; refuse before creating anything.
        print("error: MEKO_REST_BASE and MEKO_MCP_URL disagree on "
              "local vs cloud; set both to the same backend "
              "(nothing was created)", file=sys.stderr)
        return 2
    client = MekoLiveClient()
    name = f"handoff-ledger-e2e-{int(time.time())}"
    created = client.create_datapack(
        name, "ContextCon Handoff Ledger end-to-end story datapack")
    datapack_id = created["datapack_id"]
    print("created fresh datapack", name, datapack_id)
    before = client.describe_datapack(datapack_id)
    print("counts before", {k: before.get(k) for k in (
        "memory_count", "knowledge_count", "collective_memory_count")})

    store = MekoAdapterStore(
        LiveMekoTransport(
            client, datapack_id,
            knowledge_upload="file" if scope == "local" else "document"), datapack_id,
        QuotaBudget(turns_limit=1000, memory_adds_limit=10000))
    for title, body in RUNBOOK:
        store.add_knowledge(KnowledgeDoc(title=title, body=body))
    IntakeAgent().run(store, "Checkout returns 5xx since the deploy")
    InvestigatorAgent().run(store)
    ApproverAgent().run(store)
    second = IntakeAgent().run(store, "Checkout 5xx again on EU region")
    brief = SecondShiftAgent().brief(store)

    decisions = store.decisions()
    shared = store.shared_memories()
    print(brief)
    print(f"\nSecond ticket classified as: {second.choice}")
    print("decisions readback:", len(decisions),
          [f"{d.agent}:{d.choice}" for d in decisions])
    print("shared memories readback:", len(shared),
          [m.text[:80] for m in shared])
    print("budget", json.dumps(store.budget.snapshot()))
    after = client.describe_datapack(datapack_id)
    print("counts after", {k: after.get(k) for k in (
        "memory_count", "knowledge_count", "collective_memory_count")})
    assert second.choice.startswith("known-pattern"), second.choice
    assert len(decisions) == 4, len(decisions)
    assert shared, "no shared memory read back from Meko"
    print("E2E OK: story ran end-to-end on Meko datapack", datapack_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
