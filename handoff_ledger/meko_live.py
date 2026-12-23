"""Live Meko transport (REST datapack API + MCP tools).

Wire format from official docs (docs.mekodata.ai/reference/datapack-api
and /reference/mcp-server, read 2026-12-23):
- REST base https://api.mekodata.ai/api/v1, Bearer key + User-Agent.
- MCP https://mcp.mekodata.ai/mcp, JSON-RPC tools/call, datapack_id
  selects the datapack. Memory/knowledge search stay on MCP.
- Tools: memory_add, memory_search, memory_get_all, memory_promote,
  knowledgebase_search, artifact_put, artifact_get, datapack_create/list.

API key comes from MEKO_API_KEY env or ~/.config/meko/env (0600),
never from the repo. NOT live-verified until verify_live.py runs
against the real account; response parsing is defensive and fails
loudly on shape drift.
"""
from __future__ import annotations

import base64
import json
import os
import tempfile
import urllib.request

from .meko_adapter import TransportError

# Env override allows the open-source local server (127.0.0.1:7777)
# as an equivalent-verification path while Meko Cloud datapack
# creation is down (yugabyte/meko#589, since 2026-12-22). Local
# runs must be reported as local, never as cloud live.
REST_BASE = os.environ.get(
    "MEKO_REST_BASE", "https://api.mekodata.ai/api/v1").rstrip("/")
MCP_URL = os.environ.get("MEKO_MCP_URL", "https://mcp.mekodata.ai/mcp")
USER_AGENT = "handoff-ledger/1.0"


def load_api_key() -> str:
    key = os.environ.get("MEKO_API_KEY", "").strip()
    if key:
        return key
    path = os.path.expanduser("~/.config/meko/env")
    if os.path.exists(path):
        for line in open(path):
            if line.startswith("MEKO_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"')
    raise TransportError(
        "MEKO_API_KEY not set (env or ~/.config/meko/env 0600)")


class MekoLiveClient:
    def __init__(self, api_key: str | None = None, opener=None):
        self._key = api_key or load_api_key()
        self._opener = opener or urllib.request.urlopen
        self._rpc_id = 0

    def _request(self, url, body=None, method=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            url, data=data, method=method or ("POST" if data else "GET"),
            headers={"Authorization": f"Bearer {self._key}",
                     "User-Agent": USER_AGENT,
                     "Content-Type": "application/json",
                     "Accept": "application/json, text/event-stream"})
        try:
            with self._opener(req, timeout=60) as resp:
                raw = resp.read().decode()
        except Exception as e:  # HTTPError carries body; surface code only
            code = getattr(e, "code", None)
            raise TransportError(f"Meko call failed http={code}") from e
        # MCP streamable HTTP may answer SSE: take last data: line.
        if raw.lstrip().startswith(("event:", "data:")):
            lines = [l[5:].strip() for l in raw.splitlines()
                     if l.startswith("data:")]
            raw = lines[-1] if lines else "{}"
        try:
            return json.loads(raw) if raw.strip() else {}
        except ValueError as e:
            raise TransportError("Meko response not JSON") from e

    # REST datapack management
    def list_datapacks(self):
        body = self._request(f"{REST_BASE}/datapacks?limit=100")
        data = body.get("data", [])
        # Cloud: data.items; local 1.20261215.0: data is the list.
        return data.get("items", []) if isinstance(data, dict) else data

    def create_datapack(self, name, description=""):
        body = self._request(f"{REST_BASE}/datapacks",
                             {"name": name, "description": description})
        data = body.get("data", {})
        return data[0] if isinstance(data, list) and data else data

    def describe_datapack(self, datapack_id):
        body = self._request(f"{REST_BASE}/datapacks/{datapack_id}")
        return body.get("data", body)

    # MCP tools/call
    def call_tool(self, name, arguments):
        self._rpc_id += 1
        body = self._request(MCP_URL, {
            "jsonrpc": "2.0", "id": self._rpc_id, "method": "tools/call",
            "params": {"name": name, "arguments": arguments}})
        if "error" in body:
            raise TransportError(f"MCP {name} error: "
                                 f"{body['error'].get('message', '')[:200]}")
        result = body.get("result", {})
        if result.get("isError"):
            raise TransportError(f"MCP {name} isError")
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            # Local 1.20261215.0 wraps payload as JSON string in
            # structuredContent.result; cloud may return it direct.
            inner = structured.get("result")
            if isinstance(inner, str):
                try:
                    parsed = json.loads(inner)
                    if isinstance(parsed, dict):
                        return parsed
                    return {"result": parsed}
                except ValueError:
                    return {"text": inner}
            if isinstance(inner, dict):
                return inner
            return structured
        texts = [c.get("text", "") for c in result.get("content", [])
                 if isinstance(c, dict)]
        for text in texts:
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                continue
        return {"text": "\n".join(texts)}


class LiveMekoTransport:
    """Transport seam over the live client; one datapack.

    Records ride as JSON text in memory/artifact payloads so the audit
    trail round-trips exactly; search results are filtered client-side
    to records whose JSON parses (foreign memories are ignored, counted).
    """

    def __init__(self, client: MekoLiveClient, datapack_id: str):
        self._c = client
        self._dp = datapack_id
        self.foreign_ignored = 0
        self._conv = None
        self._server_ids = {}

    def _conversation(self):
        if self._conv is None:
            out = self._c.call_tool("conversation_create", {
                "datapack_id": self._dp, "title": "handoff-ledger",
                "agent_id": "handoff_ledger:contextcon"})
            self._conv = (out.get("conversation_id") or out.get("id")
                          or (out.get("conversation") or {}).get("id"))
            if not self._conv:
                raise TransportError(
                    f"conversation_create no id: {sorted(out)}")
        return self._conv

    def _tool(self, name, args):
        return self._c.call_tool(name, {
            "conversation_id": self._conversation(),
            "datapack_id": self._dp, **args})

    def _parse_records(self, items, marker):
        records = []
        for item in items or []:
            if isinstance(item, str):
                text = item
            else:
                text = (item.get("text") or item.get("content")
                        or item.get("memory") or item.get("chunk")
                        or item.get("snippet") or item.get("data")
                        or item.get("chunk_text") or "")
            try:
                payload = json.loads(text)
            except (ValueError, TypeError):
                self.foreign_ignored += 1
                continue
            if isinstance(payload, dict) and payload.get("_hl") == marker:
                records.append(payload["record"])
            else:
                self.foreign_ignored += 1
        return records

    def call(self, operation, payload):
        dp = self._dp
        if operation == "add_memory":
            rec = payload["record"]
            out = self._tool("memory_add", {
                "text": json.dumps({"_hl": "memory", "record": rec})})
            results = out.get("results") or []
            server_id = (out.get("id") or out.get("memory_id")
                         or (results[0].get("id") if results else None))
            if server_id:
                self._server_ids[rec["id"]] = str(server_id)
            return {"id": rec["id"]}
        if operation == "search_memories":
            # Semantic memory_search alone missed the promoted pattern
            # memory on local 1.20261215.0 (records ride as JSON text;
            # second ticket classified new-pattern despite shared
            # readback=1, 2026-12-23 E2E). Audit recall must be exact,
            # so merge semantic hits with memory_get_all readback and
            # apply the store's visibility + term rules client-side.
            out = self._tool("memory_search", {
                "query": " ".join(payload["query_terms"]) or "handoff",
                "limit": 25})
            records = self._parse_records(out.get("results"), "memory")
            promoted = self._parse_records(
                (lambda o: o.get("memories") or o.get("promoted_memories")
                 or o.get("results") or [])(
                    self._tool("memory_get_all", {"promoted": True})),
                "memory")
            promoted_ids = {r.get("id") for r in promoted}
            if not payload.get("shared_only"):
                all_out = self._tool("memory_get_all", {"promoted": False})
                records += self._parse_records(
                    all_out.get("memories")
                    or all_out.get("promoted_memories")
                    or all_out.get("results") or [], "memory")
            records += promoted
            terms = [str(t).casefold() for t in payload["query_terms"]]
            seen, kept = set(), []
            for rec in records:
                if rec.get("id") in seen:
                    continue
                seen.add(rec.get("id"))
                is_shared = rec.get("id") in promoted_ids or rec.get("shared")
                if payload.get("shared_only") and not is_shared:
                    continue
                if not is_shared:
                    requester = payload.get("requester")
                    if not requester or str(requester).casefold() != str(
                            rec.get("source_agent", "")).casefold():
                        continue
                surface = (str(rec.get("text", "")) + " "
                           + " ".join(rec.get("tags") or [])).casefold()
                if terms and not any(t in surface for t in terms):
                    continue
                if is_shared:
                    rec = {**rec, "shared": True}
                kept.append(rec)
            return {"records": kept}
        if operation == "promote_memory":
            server_id = self._server_ids.get(
                payload["memory_id"], payload["memory_id"])
            self._tool("memory_promote", {"memory_ids": [server_id]})
            return {"ok": True}
        if operation == "add_knowledge":
            rec = payload["record"]
            content = json.dumps({"_hl": "knowledge", "record": rec})
            # knowledgebase_search only finds KB-indexed docs, not
            # artifacts; upload_file indexes (local-verified 2026-12-23).
            with tempfile.NamedTemporaryFile(
                    "w", suffix=".json", delete=False,
                    prefix=f"knowledge-{rec['id']}-") as fh:
                fh.write(content)
                path = fh.name
            try:
                self._tool("knowledgebase_upload_file", {"path": path})
            finally:
                os.unlink(path)
            return {"id": rec["id"]}
        if operation == "search_knowledge":
            out = self._tool("knowledgebase_search", {
                "query": " ".join(payload["query_terms"]) or "handoff"})
            return {"records": self._parse_records(
                out.get("results"), "knowledge")}
        if operation == "add_artifact":
            rec = payload["record"]
            content = json.dumps({"_hl": "artifact", "record": rec})
            out = self._tool("artifact_put", {
                "filename": rec["name"] + ".json",
                "content_base64": base64.b64encode(
                    content.encode()).decode(),
                "content_type": "application/json"})
            return {"id": str(out.get("content_hash") or out.get("id")
                              or rec["id"])}
        if operation == "record_decision":
            rec = payload["record"]
            out = self._tool("memory_add", {
                "text": json.dumps({"_hl": "decision", "record": rec})})
            return {"id": str(out.get("id") or out.get("memory_id")
                              or rec["id"])}
        if operation in ("decisions", "shared_memories"):
            out = self._tool("memory_get_all", {
                "promoted": operation == "shared_memories"})
            marker = "decision" if operation == "decisions" else "memory"
            items = (out.get("memories") or out.get("promoted_memories")
                     or out.get("results") or [])
            return {"records": self._parse_records(items, marker)}
        if operation == "artifacts":
            raise TransportError(
                "artifacts list has no MCP list tool; use artifact_get "
                "by name (verify_live checks this against the account)")
        raise TransportError(f"unknown operation: {operation!r}")
