"""End-to-end story on a real Meko datapack (local self-hosted or cloud).

Runs the full demo story -- seed runbook knowledge -> intake ->
investigator (promotes learned pattern private->shared) -> approver
(artifact) -> second ticket classified from shared memory ->
cold-start second-shift brief -- against MekoAdapterStore over the
live transport, in a FRESH datapack so counts/decisions are exact.
Prints readback evidence: datapack counts before/after, decisions,
shared memories, second-ticket choice. Asserts known-pattern.

Local self-hosted (official Apache-2.0 binary, while Meko Cloud
datapack creation is down, yugabyte/meko#589):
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
                                       LiveMekoTransport, MekoLiveClient)
from handoff_ledger.models import KnowledgeDoc


def main():
    local = "127.0.0.1" in REST_BASE or "localhost" in REST_BASE
    print(f"endpoint: {REST_BASE} ({'LOCAL self-hosted' if local else 'CLOUD'})")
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
        LiveMekoTransport(client, datapack_id), datapack_id,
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
