"""Live Meko verification: run once MEKO_API_KEY is in env/~/.config/meko/env.

Creates (or reuses) datapack 'handoff-ledger', runs each MemoryStore
method once against the real account, prints per-method result and
datapack counts before/after for quota reconciliation. Spends ~10
calls of the 1,000-turn free tier. Never prints the key.
"""
import json
import sys

from handoff_ledger.meko_adapter import MekoAdapterStore, QuotaBudget
from handoff_ledger.meko_live import LiveMekoTransport, MekoLiveClient
from handoff_ledger.models import Artifact, Decision, KnowledgeDoc, MemoryItem


def main():
    client = MekoLiveClient()
    packs = client.list_datapacks()
    pack = next((p for p in packs
                 if p.get("datapack_name") == "handoff-ledger"), None)
    if pack is None:
        created = client.create_datapack(
            "handoff-ledger", "ContextCon Handoff Ledger demo datapack")
        datapack_id = created["datapack_id"]
        print("created datapack", datapack_id)
    else:
        datapack_id = pack["datapack_id"]
        print("reuse datapack", datapack_id)
    before = client.describe_datapack(datapack_id)
    print("counts before", {k: before.get(k) for k in (
        "memory_count", "knowledge_count", "collective_memory_count")})

    store = MekoAdapterStore(
        LiveMekoTransport(client, datapack_id), datapack_id,
        QuotaBudget(turns_limit=1000, memory_adds_limit=10000))
    results = {}
    mid = store.add_memory(MemoryItem(
        text="verify_live probe memory", source_agent="verify",
        tags=["probe"]))
    results["add_memory"] = mid
    results["search_memories"] = len(store.search_memories(["probe"]))
    kid = store.add_knowledge(KnowledgeDoc(
        title="probe doc", body="verify_live knowledge probe"))
    results["add_knowledge"] = kid
    results["search_knowledge"] = len(store.search_knowledge(["probe"]))
    aid = store.add_artifact(Artifact(
        name="probe-artifact", content="verify_live", produced_by="verify"))
    results["add_artifact"] = aid
    did = store.record_decision(Decision(
        agent="verify", question="probe?", choice="yes",
        evidence=["verify_live"], rejected=["no"], memory_ids_used=[mid],
        confidence=0.9))
    results["record_decision"] = did
    results["decisions"] = len(store.decisions())
    store.promote_memory(mid)
    results["promote_memory"] = "ok"
    results["shared_memories"] = len(store.shared_memories())
    print(json.dumps(results, indent=2))
    print("budget", json.dumps(store.budget.snapshot()))
    after = client.describe_datapack(datapack_id)
    print("counts after", {k: after.get(k) for k in (
        "memory_count", "knowledge_count", "collective_memory_count")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
