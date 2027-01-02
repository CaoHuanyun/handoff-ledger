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
import hashlib
import ipaddress
import json
import os
import socket
import tempfile
import urllib.parse
import urllib.request

from .meko_adapter import TransportError
from .memory_store import _norm_text

# Env override allows the open-source local server (127.0.0.1:7777)
# as an equivalent-verification path. The Meko Cloud datapack was
# created 2026-12-25 after yugabyte/meko#589 cleared; per-method
# cloud verification is pending. Local runs must be reported as
# local, never as cloud live.
REST_BASE = os.environ.get(
    "MEKO_REST_BASE", "https://api.mekodata.ai/api/v1").rstrip("/")
MCP_URL = os.environ.get("MEKO_MCP_URL", "https://mcp.mekodata.ai/mcp")
USER_AGENT = "handoff-ledger/1.0"

def _is_loopback_url(url) -> bool:
    """True only if the URL's HOST is loopback (localhost / 127.0.0.0/8
    / ::1). Substring matching mislabelled remote endpoints as local:
    https://127.0.0.1.evil.example/, a /localhost path segment, and
    userinfo (http://user:127.0.0.1@api.example.com/) all read LOCAL,
    while a real http://[::1]:7777 local server read CLOUD (probe
    2026-12-24) -- and local-vs-cloud labelling is an honesty claim
    here (cloud is never claimed until it runs, #589)."""
    text = str(url or "").strip()
    if "://" not in text:
        text = "//" + text
    host = (urllib.parse.urlparse(text).hostname or "").lower()
    host = host.rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None:
        # IPv4-mapped IPv6 (::ffff:127.0.0.1) and the unspecified
        # address (0.0.0.0 / ::, which connect to this machine)
        # reach loopback but is_loopback is False for both -- a
        # local run through either read CLOUD (probe 2026-12-24).
        mapped = getattr(ip, "ipv4_mapped", None)
        if mapped is not None:
            ip = mapped
        return ip.is_loopback or ip.is_unspecified
    # inet_aton spellings of an IPv4 address -- 2130706433,
    # 0x7f000001, 0177.0.0.1, 127.1 -- all connect to 127.0.0.1
    # but are not ip_address()-parseable, so they read CLOUD too.
    # Only all-numeric hosts take this path (a DNS name never does),
    # and only a parsed loopback/unspecified result counts.
    if host and all(c in "0123456789abcdefx." for c in host):
        try:
            packed = socket.inet_aton(host)
        except OSError:
            return False
        ip = ipaddress.ip_address(socket.inet_ntoa(packed))
        return ip.is_loopback or ip.is_unspecified
    return False


def endpoint_scope(rest_base=None, mcp_url=None) -> str:
    """'local' / 'cloud' / 'mixed' for the REST+MCP endpoint pair.

    Both endpoints must agree: the story creates the datapack over
    REST and then runs memory ops over MCP, so a local REST base with
    a cloud MCP URL (or vice versa) would create state on one backend
    and operate on the other while the banner claimed a single scope.
    Callers refuse 'mixed' before creating anything or spending quota.
    """
    rest_local = _is_loopback_url(REST_BASE if rest_base is None
                                  else rest_base)
    mcp_local = _is_loopback_url(MCP_URL if mcp_url is None else mcp_url)
    if rest_local and mcp_local:
        return "local"
    if not rest_local and not mcp_local:
        return "cloud"
    return "mixed"


def redacted_endpoint_url(url) -> str:
    """Endpoint URL safe to print in the local/cloud banner.

    The banner printed REST_BASE/MCP_URL verbatim, so credentials
    embedded in the env override -- userinfo
    (https://user:pass@host/) or a query token
    (https://host/mcp?api_key=...) -- landed in terminal scrollback
    and any captured log/evidence (probe 2026-12-24). Keep only
    scheme/host/port/path (what the scope claim needs); strip
    userinfo, query, and fragment. An unparseable value is never
    echoed raw, since the raw text may itself be the secret.
    """
    text = str(url or "").strip()
    if "://" not in text:
        text = "//" + text
    try:
        parts = urllib.parse.urlparse(text)
        host = parts.hostname
        port = parts.port
    except ValueError:
        return "<unparseable endpoint>"
    if not host or any(c.isspace() for c in host):
        return "<unparseable endpoint>"
    if ":" in host:  # IPv6 literal needs brackets
        host = f"[{host}]"
    netloc = host + (f":{port}" if port else "")
    scheme = parts.scheme or "https"
    return f"{scheme}://{netloc}{parts.path}"


# Response bodies are records (field-capped at write time), never bulk
# downloads: an unbounded read() let a broken/proxied endpoint stream
# gigabytes into memory inside the 60s timeout (probe: 5MB pad body
# accepted whole). Read cap+1 and refuse anything larger loudly.
MAX_RESPONSE_BYTES = 8 * 1024 * 1024


def _strict_loads(text):
    """Strict JSON for wire data (same class as the snapshot loader).

    Python's default parser silently keeps the LAST duplicate key --
    {"id": "a", "id": "b"} presents one record to a first-wins reader
    and another here -- and accepts bare NaN/Infinity and overflowing
    floats (1e999 -> inf), none of which strict parsers accept. An
    audit record that two readers parse differently is refused whole.
    Raises ValueError, like json.loads.
    """
    def no_dupes(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON key {key!r}")
            obj[key] = value
        return obj

    def no_constant(name):
        raise ValueError(f"non-JSON constant {name}")

    def finite_float(raw):
        value = float(raw)
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"non-finite JSON number {raw}")
        return value

    try:
        return json.loads(text, object_pairs_hook=no_dupes,
                          parse_constant=no_constant,
                          parse_float=finite_float)
    except RecursionError as e:
        # Deeply nested wire data (20k '[') raised RecursionError,
        # escaping every caller's ValueError refusal path (probe
        # 2026-12-24): an ambiguous/hostile payload must read as
        # the documented ValueError, not crash the audit path.
        raise ValueError("JSON nesting too deep") from e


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


def _validate_api_key(key) -> str:
    # Blank-but-truthy config passed the old `api_key or load` check
    # (probe 2026-12-24, same class as the model-body blank-config
    # fix): "  " became the Bearer credential instead of falling
    # through to env/file, a padded key was sent verbatim, and a
    # non-str key (int/bytes) was silently stringified into the
    # header. A key containing whitespace/control characters is not
    # a credential either -- it would corrupt the Authorization
    # header. Refuse loudly at construction, never at first call.
    if type(key) is not str or not key.strip() \
            or any(c.isspace() or not c.isprintable()
                   for c in key.strip()):
        raise TransportError(
            "MEKO_API_KEY must be a non-blank string without "
            "whitespace (env or ~/.config/meko/env 0600)")
    return key.strip()


class MekoLiveClient:
    def __init__(self, api_key: str | None = None, opener=None):
        self._key = _validate_api_key(
            load_api_key() if api_key is None else api_key)
        self._opener = opener or urllib.request.urlopen
        self._rpc_id = 0
        # Wire-call counter: a read-only probe approved for <=3 wire
        # calls must be able to prove it stayed inside the budget
        # (2026-12-25 probe approval), not just claim it.
        self.wire_calls = 0

    def _request(self, url, body=None, method=None):
        self.wire_calls += 1
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            url, data=data, method=method or ("POST" if data else "GET"),
            headers={"Authorization": f"Bearer {self._key}",
                     "User-Agent": USER_AGENT,
                     "Content-Type": "application/json",
                     "Accept": "application/json, text/event-stream"})
        try:
            with self._opener(req, timeout=60) as resp:
                raw_bytes = resp.read(MAX_RESPONSE_BYTES + 1)
            if len(raw_bytes) > MAX_RESPONSE_BYTES:
                raise TransportError(
                    f"Meko response exceeds {MAX_RESPONSE_BYTES} bytes; "
                    "refused without parsing")
        except TransportError:
            raise  # our own refusal above; do not rewrap as http=None
        except Exception as e:  # HTTPError carries body; surface code only
            code = getattr(e, "code", None)
            raise TransportError(f"Meko call failed http={code}") from e
        try:
            raw = raw_bytes.decode("utf-8")
        except (UnicodeDecodeError, AttributeError) as e:
            raise TransportError("Meko response not UTF-8 text") from e
        # MCP streamable HTTP may answer SSE. Parse it as SSE, not
        # "last data: line": heartbeat comment lines (": ping") may
        # precede the event, and one event's JSON may span several
        # data: lines (joined with "\n" per the SSE spec) -- both
        # used to fail as "response not JSON" on a healthy reply
        # (probe 2026-12-24). The last event with data wins, as
        # before. Plain JSON (starts with "{") skips this entirely.
        if not raw.lstrip().startswith("{"):
            events, current = [], []
            for line in raw.splitlines():
                if line.startswith("data:"):
                    current.append(line[5:].lstrip(" "))
                elif line == "" and current:
                    events.append(current)
                    current = []
                # event:/id:/retry:/comment lines carry no payload.
            if current:
                events.append(current)
            if events:
                raw = "\n".join(events[-1])
        try:
            body = _strict_loads(raw) if raw.strip() else {}
        except ValueError as e:
            raise TransportError("Meko response not JSON") from e
        # Every caller does body.get(...): a JSON list/string/number
        # response (shape drift, proxy error page parsed as JSON) must
        # fail loudly here as TransportError, not AttributeError deep
        # in list_datapacks/call_tool.
        if not isinstance(body, dict):
            raise TransportError(
                f"Meko response not a JSON object: {type(body).__name__}")
        return body

    # REST datapack management
    def list_datapacks(self):
        body = self._request(f"{REST_BASE}/datapacks?limit=100")
        data = body.get("data", [])
        # Cloud: data.items; local 1.20261215.0: data is the list.
        items = data.get("items", []) if isinstance(data, dict) else data
        if not isinstance(items, list):
            raise TransportError(
                f"list_datapacks: data not a list: {type(items).__name__}")
        # Element shape too (create_datapack's id check missed this
        # path, probe 2026-12-24): a non-object item crashed
        # verify_live's reuse scan on p.get(...) with AttributeError,
        # and a padded datapack_id was handed on verbatim to
        # describe/transport, addressing a different datapack than
        # the one listed. Validate/normalise ids that are present
        # (some shapes carry only "id"); absence is the caller's
        # reuse decision, never a silent verbatim pass-through.
        out = []
        for item in items:
            if not isinstance(item, dict):
                raise TransportError(
                    "list_datapacks: item not an object: "
                    f"{type(item).__name__}")
            item = dict(item)
            for field in ("datapack_id", "id"):
                if field in item:
                    checked = _server_id(item[field], "datapack")
                    if not checked:
                        raise TransportError(
                            f"list_datapacks: empty {field}")
                    item[field] = checked
            out.append(item)
        return out

    def create_datapack(self, name, description=""):
        body = self._request(f"{REST_BASE}/datapacks",
                             {"name": name, "description": description})
        data = body.get("data", {})
        out = data[0] if isinstance(data, list) and data else data
        if not isinstance(out, dict) or not out:
            # An empty/list response used to reach the caller, which
            # then crashed on created["datapack_id"] with TypeError
            # instead of a loud transport failure (cf. #589 HTTP 500
            # retries: shape drift must read as transport, not a bug).
            raise TransportError(
                f"create_datapack: unexpected response shape: "
                f"{type(out).__name__}")
        # The datapack_id is the one server id every later call is
        # addressed by, yet it was the one _server_id never checked
        # (conversation/memory ids were, 2026-12-24): a missing id
        # crashed the scripts on created["datapack_id"] AFTER the
        # datapack was created, and a blank/padded id was sent
        # verbatim to describe/transport/adapter -- addressing a
        # different (or no) datapack than the one just created.
        dp_id = _server_id(out.get("datapack_id"), "datapack")
        if not dp_id:
            raise TransportError(
                "create_datapack: response has no datapack_id")
        out = {**out, "datapack_id": dp_id}
        return out

    def describe_datapack(self, datapack_id):
        # Validate + quote the path segment: an id containing
        # "../" or "?x=" used to rewrite the request path/query
        # (probe: ../admin?x=1 reached the wire verbatim, Bearer
        # header attached).
        dp_id = _server_id(datapack_id, "datapack")
        if not dp_id:
            raise TransportError("describe_datapack: no datapack_id")
        body = self._request(
            f"{REST_BASE}/datapacks/"
            f"{urllib.parse.quote(dp_id, safe='')}")
        out = body.get("data", body)
        if not isinstance(out, dict):
            raise TransportError(
                f"describe_datapack: data not an object: "
                f"{type(out).__name__}")
        return out

    # MCP JSON-RPC (tools/list probe + tools/call)
    def _rpc(self, method, params, label):
        """One JSON-RPC round trip; returns the result object.

        Shared by tools/list and tools/call so the read-only probe
        gets the same response-id / error / shape refusals as a
        real tool call (2026-12-25 transport probe prep)."""
        self._rpc_id += 1
        rpc_id = self._rpc_id
        body = self._request(MCP_URL, {
            "jsonrpc": "2.0", "id": rpc_id, "method": method,
            "params": params})
        # The response id was never checked against the request id
        # (probe 2026-12-24): a reply carrying another call's id --
        # a stale/foreign JSON-RPC message, e.g. the last SSE event
        # being some other response -- was accepted as THIS call's
        # result (or error), so e.g. memory_get_all could return a
        # different call's payload as the audit readback. JSON-RPC
        # requires the response id to equal the request id; a null
        # id (parse-error replies) and a string echo of the same id
        # stay accepted so a shape-drifting server is not refused
        # for formatting alone.
        resp_id = body.get("id")
        if resp_id is not None and resp_id != rpc_id \
                and resp_id != str(rpc_id):
            raise TransportError(
                f"MCP {label} response id {resp_id!r} does not match "
                f"request id {rpc_id}; refusing another call's reply")
        if "error" in body:
            err = body["error"]
            msg = err.get("message", "") if isinstance(err, dict) else err
            raise TransportError(f"MCP {label} error: {str(msg)[:200]}")
        # A reply with neither result nor error, a non-object
        # structuredContent, or content items carrying no usable
        # text all used to fall through to {"text": ""} (probe
        # 2026-12-24): memory_get_all then read back zero records
        # and the audit trail silently looked empty instead of
        # failing loudly on shape drift, like every other wire
        # shape checked in this module.
        if "result" not in body:
            raise TransportError(
                f"MCP {label} response has neither result nor error; "
                "refusing to read it as an empty payload")
        result = body.get("result", {})
        if not isinstance(result, dict):
            raise TransportError(
                f"MCP {label} result not an object: "
                f"{type(result).__name__}")
        if result.get("isError"):
            raise TransportError(f"MCP {label} isError")
        return result

    def list_tools(self):
        """Read-only MCP tools/list: tool names only, 1-3 wire calls.

        The approved 2026-12-25 probe (wire <=3, no writes, no
        datapack create/list) runs this and nothing else. Names
        are validated like server ids: a padded/blank/non-string
        name is shape drift, refused loudly, never echoed into
        evidence as if the tool existed."""
        return [t["name"] for t in self.list_tools_detailed()]

    def list_tools_detailed(self):
        """tools/list with sanitized inputSchema required fields.

        Names alone cannot catch the cloud blocker where
        knowledgebase_upload_file requires a local `path` the
        cloud server cannot read (2026-12-25 probe draft): the
        probe must see required argument names. Only name +
        required (strings) survive; descriptions/defaults/examples
        are dropped, never echoed into evidence. Pagination:
        nextCursor is followed for at most 3 pages total (the
        probe wire budget); a cursor still pending after page 3,
        a blank/non-string cursor, or a duplicate tool name
        across pages is shape drift, refused loudly instead of
        silently judging a partial tool list as complete."""
        names = []
        seen_names = set()
        cursor = None
        for _page in range(3):
            params = {} if cursor is None else {"cursor": cursor}
            result = self._rpc("tools/list", params, "tools/list")
            tools = result.get("tools")
            if not isinstance(tools, list):
                raise TransportError(
                    f"tools/list: tools not a list: "
                    f"{type(tools).__name__}")
            for tool in tools:
                if not isinstance(tool, dict):
                    raise TransportError(
                        "tools/list: tool not an object: "
                        f"{type(tool).__name__}")
                name = _server_id(tool.get("name"), "tool")
                if not name:
                    raise TransportError("tools/list: tool with no name")
                schema = tool.get("inputSchema") or {}
                if not isinstance(schema, dict):
                    raise TransportError(
                        f"tools/list: {name} inputSchema not an object")
                required = schema.get("required") or []
                if not isinstance(required, list) or not all(
                        isinstance(r, str) and r for r in required):
                    raise TransportError(
                        f"tools/list: {name} required not a string list")
                props = schema.get("properties") or {}
                if not isinstance(props, dict):
                    raise TransportError(
                        f"tools/list: {name} properties not an object")
                if name in seen_names:
                    raise TransportError(
                        f"tools/list: duplicate tool name {name}")
                seen_names.add(name)
                names.append({"name": name, "required": list(required),
                              "properties": sorted(props)})
            cursor = result.get("nextCursor")
            if cursor is None:
                return names
            if not isinstance(cursor, str) or not cursor.strip() or cursor != cursor.strip():
                raise TransportError("tools/list: nextCursor not a clean string")
        raise TransportError("tools/list: pagination exceeds 3-page probe budget")

    def call_tool(self, name, arguments):
        result = self._rpc("tools/call",
                           {"name": name, "arguments": arguments}, name)
        structured = result.get("structuredContent")
        if structured is not None and not isinstance(structured, dict):
            raise TransportError(
                f"MCP {name} structuredContent not an object: "
                f"{type(structured).__name__}")
        if isinstance(structured, dict):
            # Local 1.20261215.0 wraps payload as JSON string in
            # structuredContent.result; cloud may return it direct.
            inner = structured.get("result")
            if isinstance(inner, str):
                try:
                    parsed = _strict_loads(inner)
                    if isinstance(parsed, dict):
                        return parsed
                    return {"result": parsed}
                except ValueError:
                    return {"text": inner}
            if isinstance(inner, dict):
                return inner
            return structured
        content = result.get("content", [])
        if not isinstance(content, list):
            raise TransportError(
                f"MCP {name} content not a list: "
                f"{type(content).__name__}")
        texts = [c.get("text", "") for c in content
                 if isinstance(c, dict)
                 and isinstance(c.get("text", ""), str)]
        if content and not texts:
            raise TransportError(
                f"MCP {name} content carries no text payload "
                f"({len(content)} item(s)); refusing to read it "
                "as an empty result")
        for text in texts:
            try:
                parsed = _strict_loads(text)
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                continue
        return {"text": "\n".join(texts)}


def _server_id(value, what):
    """A server-issued id (conversation / memory) safe to send back.

    Shape drift here was silent or crashing (probe 2026-12-24): a
    padded memory id ("  srv1\\n") was stored verbatim and later sent
    to memory_promote, which then reported ok for an id that matches
    nothing -- promotion governance silently not applied; a blank
    conversation id was accepted as a live session; and a non-list
    ``results`` crashed add_memory with AttributeError after the
    write had already landed. Numeric ids keep working (str()).
    Returns None for an absent/empty value so callers can fall
    through to the next candidate field.
    """
    if value is None or value == "":
        return None
    if type(value) is int:
        return str(value)
    if type(value) is not str or value != value.strip() \
            or any(c.isspace() or not c.isprintable() for c in value):
        raise TransportError(f"{what} id malformed: {value!r}")
    return value


class LiveMekoTransport:
    """Transport seam over the live client; one datapack.

    Records ride as JSON text in memory/artifact payloads so the audit
    trail round-trips exactly; search results are filtered client-side
    to records whose JSON parses (foreign memories are ignored, counted).
    """

    def __init__(self, client: MekoLiveClient, datapack_id: str,
                 knowledge_upload: str = "document"):
        # Cloud tools/list (2026-12-25 probe, wire=1) has no
        # knowledgebase_upload_file; it has
        # knowledgebase_upload_document (content form). Local
        # 1.20261215.0 was verified with upload_file+path. The
        # caller picks by endpoint scope; never guess/fallback
        # mid-run (a fallback would spend extra wire and could
        # double-index).
        if knowledge_upload not in ("document", "file"):
            raise TransportError(
                f"knowledge_upload must be document/file: "
                f"{knowledge_upload!r}")
        self._knowledge_upload = knowledge_upload
        self._c = client
        # Same datapack-id shape check as create/describe: a blank
        # or padded id was stored verbatim and sent on every tool
        # call, so writes landed in (or were refused by) a datapack
        # other than the one the banner/counts described.
        dp_id = _server_id(datapack_id, "datapack")
        if not dp_id:
            raise TransportError(
                "LiveMekoTransport: no datapack_id")
        self._dp = dp_id
        self.foreign_ignored = 0
        self._conv = None
        self._server_ids = {}

    def _conversation(self):
        if self._conv is None:
            out = self._c.call_tool("conversation_create", {
                "datapack_id": self._dp, "title": "handoff-ledger",
                "agent_id": "handoff_ledger:contextcon"})
            conv = out.get("conversation")
            self._conv = (
                _server_id(out.get("conversation_id"), "conversation")
                or _server_id(out.get("id"), "conversation")
                or _server_id(conv.get("id") if isinstance(conv, dict)
                              else None, "conversation"))
            if not self._conv:
                raise TransportError(
                    f"conversation_create no id: {sorted(out)}")
        return self._conv

    def _tool(self, name, args):
        return self._c.call_tool(name, {
            "conversation_id": self._conversation(),
            "datapack_id": self._dp, **args})

    def _parse_records(self, items, marker):
        if items is None:
            items = []
        if not isinstance(items, list):
            raise TransportError(
                f"record list not a list: {type(items).__name__}")
        records = []
        for item in items:
            if isinstance(item, str):
                text = item
            elif isinstance(item, dict):
                text = next(
                    (item[k] for k in ("text", "content", "memory",
                                       "chunk", "snippet", "data",
                                       "chunk_text")
                     if isinstance(item.get(k), str) and item[k]), "")
            else:
                raise TransportError(
                    f"record item not text/object: "
                    f"{type(item).__name__}")
            try:
                payload = _strict_loads(text)
            except (ValueError, TypeError):
                # Foreign memories stay ignored, but an own-marker
                # record that only parses leniently (duplicate keys,
                # NaN) is ambiguous audit data: refuse loudly instead
                # of silently dropping it as foreign. The lenient
                # re-parse only decides whose record it is.
                try:
                    lenient = json.loads(text)
                except (ValueError, TypeError, RecursionError):
                    lenient = None
                if isinstance(lenient, dict) \
                        and lenient.get("_hl") == marker:
                    raise TransportError(
                        f"malformed {marker} record in datapack: "
                        "not strict JSON (duplicate keys or "
                        "non-finite numbers refused)")
                self.foreign_ignored += 1
                continue
            if isinstance(payload, dict) and payload.get("_hl") == marker:
                record = payload.get("record")
                if not isinstance(record, dict):
                    # Our own marker with a missing/non-object record is
                    # corruption of the audit trail, not a foreign
                    # memory: fail loudly instead of KeyError, or
                    # silently dropping a decision/memory.
                    raise TransportError(
                        f"malformed {marker} record in datapack: "
                        f"record is {type(record).__name__}")
                records.append(record)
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
            if not isinstance(results, list) or (
                    results and not isinstance(results[0], dict)):
                raise TransportError(
                    "memory_add results malformed: "
                    f"{type(results).__name__}")
            server_id = (
                _server_id(out.get("id"), "memory")
                or _server_id(out.get("memory_id"), "memory")
                or _server_id(results[0].get("id") if results else None,
                              "memory"))
            if server_id:
                self._server_ids[rec["id"]] = server_id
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
            # Same recall norm as the local store (_norm_text:
            # NFKC + invisible-strip + whitespace collapse), not
            # casefold-only: fullwidth / zero-width-split shared
            # text read as the query term but never recalled live
            # while the local store hit it (probe 2027-01-01).
            terms = [_norm_text(str(t)) for t in payload["query_terms"]]
            seen, kept = set(), []
            for rec in records:
                if rec.get("id") in seen:
                    continue
                seen.add(rec.get("id"))
                if "shared" in rec and not isinstance(rec["shared"], bool):
                    raise TransportError(
                        "memory record shared flag not a bool: "
                        f"{rec['shared']!r} (refusing to guess "
                        "private vs shared)")
                is_shared = (rec.get("id") in promoted_ids
                             or rec.get("shared") is True)
                if payload.get("shared_only") and not is_shared:
                    continue
                if not is_shared:
                    requester = payload.get("requester")
                    if not requester or str(requester).casefold() != str(
                            rec.get("source_agent", "")).casefold():
                        continue
                tags = rec.get("tags") or []
                if not isinstance(tags, list) or not all(
                        isinstance(t, str) for t in tags):
                    raise TransportError(
                        "memory record tags not a list of strings")
                surface = _norm_text(str(rec.get("text", "")) + " "
                                     + " ".join(tags))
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
            # artifacts; the upload tool indexes it.
            if self._knowledge_upload == "file":
                # Local self-hosted only (verified 2026-12-23):
                # the server reads a local temp path.
                with tempfile.NamedTemporaryFile(
                        "w", suffix=".json", delete=False,
                        prefix=f"knowledge-{rec['id']}-") as fh:
                    fh.write(content)
                    path = fh.name
                try:
                    self._tool("knowledgebase_upload_file",
                               {"path": path})
                finally:
                    os.unlink(path)
            else:
                # Cloud form (probe 2026-12-25): required
                # content_hash/content_head_base64/filename/size.
                # Head-truncation/continuation semantics are NOT
                # yet verified, so only whole-content-as-head
                # under a conservative cap is sent; larger docs
                # refuse loudly instead of silently truncating.
                # content_hash is sha256 hex (assumption to verify
                # on the approved full run; a mismatch must fail
                # there, not be papered over here).
                raw = content.encode()
                if len(raw) > 65536:
                    raise TransportError(
                        f"knowledge doc {len(raw)} bytes exceeds "
                        "65536 whole-head cap; upload_document "
                        "continuation semantics unverified")
                self._tool("knowledgebase_upload_document", {
                    "filename": f"knowledge-{rec['id']}.json",
                    "content_hash": hashlib.sha256(raw).hexdigest(),
                    "content_head_base64":
                        base64.b64encode(raw).decode(),
                    "size": len(raw)})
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
            # Cross-session index: MCP has artifact_put/get but no
            # list tool (verified local 1.20261215.0), so the artifact
            # record is also indexed as a memory record in the same
            # datapack. A later session lists artifacts by reading
            # the index back -- server-side state, not session memory.
            # Cost: +1 memory record per artifact (counts note in
            # README); index write failure fails loudly, never leaves
            # an unlisted artifact silently.
            self._tool("memory_add", {
                "text": json.dumps(
                    {"_hl": "artifact_index", "record": rec})})
            # Return the RECORD id (as add_memory/add_knowledge do),
            # not the server content_hash: artifacts() readback
            # carries rec["id"], so a hash return value cited
            # nothing the store can list (probe 2026-12-24).
            return {"id": rec["id"]}
        if operation == "record_decision":
            rec = payload["record"]
            out = self._tool("memory_add", {
                "text": json.dumps({"_hl": "decision", "record": rec})})
            # Record id, not the server memory id: decisions()
            # readback carries rec["id"] (same probe as above).
            return {"id": rec["id"]}
        if operation in ("decisions", "shared_memories"):
            out = self._tool("memory_get_all", {
                "promoted": operation == "shared_memories"})
            marker = "decision" if operation == "decisions" else "memory"
            items = (out.get("memories") or out.get("promoted_memories")
                     or out.get("results") or [])
            return {"records": self._parse_records(items, marker)}
        if operation == "artifacts":
            # No MCP list tool: read the artifact_index records back
            # from the datapack (written by add_artifact, any session),
            # dedupe by artifact id, oldest index entry wins.
            out = self._tool("memory_get_all", {"promoted": False})
            items = (out.get("memories")
                     or out.get("promoted_memories")
                     or out.get("results") or [])
            seen, records = set(), []
            for rec in self._parse_records(items, "artifact_index"):
                rid = rec.get("id")
                if rid in seen:
                    continue
                seen.add(rid)
                records.append(rec)
            return {"records": records}
        raise TransportError(f"unknown operation: {operation!r}")
