"""Live Meko verification: run once MEKO_API_KEY is in env/~/.config/meko/env.

Creates (or reuses) datapack 'handoff-ledger', runs each MemoryStore
method once against the real account, prints per-method result and
datapack counts before/after for quota reconciliation. Spends ~10
calls of the 1,000-turn free tier. Never prints the key.
"""
import json
import sys

from handoff_ledger.meko_adapter import MekoAdapterStore, QuotaBudget
from handoff_ledger.meko_live import (MCP_URL, REST_BASE,
                                       LiveMekoTransport,
                                       MekoLiveClient, endpoint_scope,
                                       redacted_endpoint_url)
from handoff_ledger.models import Artifact, Decision, KnowledgeDoc, MemoryItem


USAGE = """usage: python3 verify_live.py [--help]

Per-method verification on a REAL Meko datapack: creates/reuses the
'handoff-ledger' datapack and spends ~10 free-tier calls. No arguments
runs it; --help/-h prints this text and touches nothing.
"""


def probe_decision(memory_id):
    # rejected must be {option, reason} entries: the old ["no"] string
    # list is refused by record_decision validation, so the live run
    # would crash mid-verification (after spending quota on the earlier
    # methods) the first time the cloud datapack path works again.
    return Decision(
        agent="verify", question="probe?", choice="yes",
        evidence=["verify_live"],
        rejected=[{"option": "no", "reason": "probe must record yes"}],
        memory_ids_used=[memory_id], confidence=0.9)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    # --help must not create a datapack or spend quota (same judge-path
    # guard as cli.py/bench.py); a typo must fail loudly, not run live.
    if args in (["--help"], ["-h"]):
        print(USAGE, end="")
        return 0
    if args:
        print("usage: python3 verify_live.py [--help]", file=sys.stderr)
        return 2
    scope = endpoint_scope(REST_BASE, MCP_URL)
    print(f"endpoint: REST {redacted_endpoint_url(REST_BASE)} "
          f"| MCP {redacted_endpoint_url(MCP_URL)} "
          f"({'LOCAL self-hosted' if scope == 'local' else scope.upper()})")
    if scope == "mixed":
        print("error: MEKO_REST_BASE and MEKO_MCP_URL disagree on "
              "local vs cloud; set both to the same backend "
              "(nothing was created)", file=sys.stderr)
        return 2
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
        # A listed pack with no usable id must not crash on
        # pack["datapack_id"] (KeyError, probe 2026-12-24) nor fall
        # through to creating a duplicate: refuse loudly.
        datapack_id = pack.get("datapack_id") or pack.get("id")
        if not datapack_id:
            print("error: existing 'handoff-ledger' datapack has no "
                  "datapack_id/id in list response; refusing to "
                  "create a duplicate (nothing was created)",
                  file=sys.stderr)
            return 2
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
    did = store.record_decision(probe_decision(mid))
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
