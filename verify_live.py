"""Live Meko verification: run once MEKO_API_KEY is in env/~/.config/meko/env.

Creates (or reuses) datapack 'handoff-ledger', runs each MemoryStore
method once against the real account, prints per-method result and
datapack counts before/after for quota reconciliation. Spends
~16 wire calls reusing the datapack (~17 creating it) of the
1,000-turn free tier. WARNING: no arguments runs this full
WRITE verification; --probe-tools is the only read-only mode.
Never prints the key.
"""
import json
import sys

from handoff_ledger.meko_adapter import (MekoAdapterStore, QuotaBudget,
                                       TransportError)
from handoff_ledger.meko_live import (MCP_URL, REST_BASE,
                                       LiveMekoTransport,
                                       MekoLiveClient, endpoint_scope,
                                       redacted_endpoint_url)
from handoff_ledger.models import Artifact, Decision, KnowledgeDoc, MemoryItem


USAGE = """usage: python3 verify_live.py [--help | --probe-tools]

Per-method verification on a REAL Meko datapack: creates/reuses the
'handoff-ledger' datapack and spends ~16 free-tier wire calls
(~17 creating the datapack). No arguments runs the full WRITE
verification; --help/-h prints this text and touches nothing.
--probe-tools is the read-only probe: MCP tools/list only
(1 wire call, pagination budget <=3), no datapack list/create,
no writes, tool names + required argument names only.
It proves key+endpoint+MCP shape before the full run is approved.
"""

# Tools LiveMekoTransport actually calls; probe fails (exit 1) if
# any is absent, so a renamed/removed tool is caught read-only
# instead of mid-verification after quota was spent on writes.
REQUIRED_TOOLS = (
    "conversation_create", "memory_add", "memory_search",
    "memory_get_all", "memory_promote",
    "knowledgebase_upload_document",
    "knowledgebase_search", "artifact_put")
PROBE_WIRE_BUDGET = 3
# Argument names LiveMekoTransport actually sends per tool
# (_tool adds conversation_id+datapack_id; conversation_create is
# sent direct). A cloud-required argument outside this set means
# the full run would fail mid-verification: probe BLOCKER (exit 3).
SENT_ARGS = {
    "conversation_create": {"datapack_id", "title", "agent_id"},
    "memory_add": {"conversation_id", "datapack_id", "text"},
    "memory_search": {"conversation_id", "datapack_id", "query", "limit"},
    "memory_get_all": {"conversation_id", "datapack_id", "promoted"},
    "memory_promote": {"conversation_id", "datapack_id", "memory_ids"},
    "knowledgebase_upload_document": {
        "conversation_id", "datapack_id", "filename", "content_hash",
        "content_head_base64", "size"},
    "knowledgebase_search": {"conversation_id", "datapack_id", "query"},
    "artifact_put": {"conversation_id", "datapack_id", "filename",
                     "content_base64", "content_type"},
}


def probe_tools(client=None):
    """One read-only tools/list; returns process exit code."""
    scope = endpoint_scope(REST_BASE, MCP_URL)
    print(f"endpoint: REST {redacted_endpoint_url(REST_BASE)} "
          f"| MCP {redacted_endpoint_url(MCP_URL)} "
          f"({'LOCAL self-hosted' if scope == 'local' else scope.upper()})")
    if scope == "mixed":
        print("error: MEKO_REST_BASE and MEKO_MCP_URL disagree on "
              "local vs cloud; set both to the same backend "
              "(nothing was sent)", file=sys.stderr)
        return 2
    client = MekoLiveClient() if client is None else client
    # Fail closed before sending: the wire budget must be
    # mechanically provable, so an injected client without a
    # wire_calls counter starting at 0 is refused (0 sent),
    # never trusted on a verbal count.
    if getattr(client, "wire_calls", None) != 0:
        print("error: probe client must expose wire_calls == 0 "
              "before sending (nothing was sent)", file=sys.stderr)
        return 1
    try:
        detailed = client.list_tools_detailed()
    except TransportError as exc:
        print(f"error: probe transport failed after "
              f"{client.wire_calls} wire call(s): {exc} "
              f"(stopped, no retry)", file=sys.stderr)
        return 1
    names = [t["name"] for t in detailed]
    required_map = {t["name"]: t["required"] for t in detailed
                    if t["name"] in REQUIRED_TOOLS}
    wire = client.wire_calls
    print(json.dumps({"probe": "tools/list", "tool_count": len(names),
                      "tools": sorted(names), "wire_calls": wire,
                      "required_args": required_map}, indent=2))
    if wire > PROBE_WIRE_BUDGET:
        print(f"error: probe used {wire} wire calls, budget "
              f"{PROBE_WIRE_BUDGET}", file=sys.stderr)
        return 1
    missing = [t for t in REQUIRED_TOOLS if t not in names]
    if missing:
        print(f"BLOCKER: required tools missing: {missing}",
              file=sys.stderr)
        return 3
    blockers = []
    for tool in REQUIRED_TOOLS:
        extra = [r for r in required_map.get(tool, [])
                 if r not in SENT_ARGS[tool]]
        if extra:
            blockers.append(f"{tool} requires unsent {extra}")
    upload = next(t for t in detailed
                  if t["name"] == "knowledgebase_upload_document")
    if "path" in upload["required"]:
        blockers.append(
            "knowledgebase_upload_document requires path "
            "(CLOUD_PATH_RISK: cloud cannot read a local temp path)")
    if blockers:
        print("BLOCKER: " + "; ".join(blockers), file=sys.stderr)
        return 3
    print("probe ok: all required tools present, no unsent required "
          "args, no writes made")
    return 0


def probe_decision(memory_id):
    # rejected must be {option, reason} entries: the old ["no"] string
    # list is refused by record_decision validation, so the live run
    # would crash mid-verification (after spending quota on the earlier
    # methods) when the pending cloud verification run happens.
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
    if args == ["--probe-tools"]:
        return probe_tools()
    if args:
        print("usage: python3 verify_live.py [--help | --probe-tools]",
              file=sys.stderr)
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
        LiveMekoTransport(
            client, datapack_id,
            knowledge_upload="file" if scope == "local" else "document"), datapack_id,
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
    try:
        sys.exit(main())
    except TransportError as exc:
        # Clean判定行 instead of a traceback: a mid-run failure
        # may already have written cloud records, so the stop
        # instruction is part of the output, not tribal knowledge.
        print(f"error: live verification stopped: {exc} "
              f"(no retry; report wire count + counts before/after)",
              file=sys.stderr)
        sys.exit(1)
