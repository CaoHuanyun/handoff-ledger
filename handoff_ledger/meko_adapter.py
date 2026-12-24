"""Meko adapter readiness layer: codec + quota budget + transport seam.

This module deliberately contains NO live endpoint, URL, or auth scheme.
The Meko account does not exist yet (ISSUES.md P0-2), and guessing the
wire format would produce a demo that breaks on stage. What CAN be
built and proven locally, before registration, is everything around the
wire:

- a strict JSON codec for every record type (the payloads the live
  transport will carry, round-trip tested);
- a conservative quota budget (official pricing page says 5 datapacks /
  500 turns / 5,000 memory adds; docs say 10 / 1,000 -- budget against
  the smaller numbers until the account read-back replaces them) that
  refuses an operation BEFORE it would exceed the budget, so a demo run
  can never silently burn the free tier;
- a transport protocol: one ``call(operation, payload) -> dict`` seam.
  ``FakeMekoTransport`` implements it in-process over a
  ``LocalMemoryStore`` so the full agent story is proven end-to-end
  through serialization, dispatch, and budget accounting -- labelled
  fake everywhere, making no live-Meko claim;
- ``MekoAdapterStore``: the ``MemoryStore`` protocol implemented over
  any transport, with response-shape validation so a malformed live
  response fails loudly instead of corrupting the audit trail.

When registration is approved, the remaining work is exactly one class:
a live transport whose operation mapping is verified method-by-method
against the real account (see the external P0 prep pack). Nothing else
in the app changes.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Protocol

from .memory_store import (LocalMemoryStore, _identity_key,
                           _require_str, _validate_query_terms)
from .models import Artifact, Decision, KnowledgeDoc, MemoryItem


class QuotaExceeded(RuntimeError):
    """Raised before an operation that would exceed the local budget."""


class TransportError(RuntimeError):
    """Raised when a transport response does not match the contract."""


# operation -> (Meko primitive, is_write). The 10 MemoryStore methods.
OPERATIONS: dict[str, tuple[str, bool]] = {
    "add_memory": ("memory / learning", True),
    "search_memories": ("memory / shared memory", False),
    "promote_memory": ("shared memory (promotion gate)", True),
    "add_knowledge": ("knowledge base", True),
    "search_knowledge": ("knowledge base", False),
    "add_artifact": ("artifacts", True),
    "record_decision": ("decision tracing", True),
    "decisions": ("decision tracing", False),
    "artifacts": ("artifacts", False),
    "shared_memories": ("shared memory", False),
}


@dataclass
class QuotaBudget:
    """Conservative free-tier budget; account read-back replaces defaults.

    Cost model is an explicit local estimate (1 turn per operation, plus
    1 memory-add per add_memory) until per-method deduction is measured
    on the live account. Charging happens on attempt: a failed live call
    may still have consumed quota, so the budget never assumes a refund.
    """

    turns_limit: int = 500          # pricing page (docs claim 1,000)
    memory_adds_limit: int = 5000   # pricing page
    turns_used: int = 0
    memory_adds_used: int = 0
    calls_by_operation: dict = field(default_factory=dict)

    def charge(self, operation: str) -> None:
        if operation not in OPERATIONS:
            raise TransportError(f"unknown operation: {operation!r}")
        add_cost = 1 if operation == "add_memory" else 0
        if self.turns_used + 1 > self.turns_limit:
            raise QuotaExceeded(
                f"turn budget exhausted ({self.turns_used}/"
                f"{self.turns_limit}); refusing {operation} before call")
        if self.memory_adds_used + add_cost > self.memory_adds_limit:
            raise QuotaExceeded(
                f"memory-add budget exhausted ({self.memory_adds_used}/"
                f"{self.memory_adds_limit}); refusing {operation}")
        self.turns_used += 1
        self.memory_adds_used += add_cost
        self.calls_by_operation[operation] = \
            self.calls_by_operation.get(operation, 0) + 1

    def snapshot(self) -> dict:
        return {
            "turns_used": self.turns_used,
            "turns_limit": self.turns_limit,
            "memory_adds_used": self.memory_adds_used,
            "memory_adds_limit": self.memory_adds_limit,
            "calls_by_operation": dict(self.calls_by_operation),
            "cost_model": "local estimate: 1 turn/op, pending live "
                          "per-method deduction measurement",
        }


# ---------------------------------------------------------------- codec
_RECORD_FIELDS = {
    MemoryItem: {"text", "source_agent", "tags", "shared", "id",
                 "created_at"},
    KnowledgeDoc: {"title", "body", "id"},
    Artifact: {"name", "content", "produced_by", "id"},
    Decision: {"agent", "question", "choice", "evidence", "rejected",
               "memory_ids_used", "confidence", "id", "created_at"},
}


def record_to_payload(record) -> dict:
    if type(record) not in _RECORD_FIELDS:
        raise TransportError(f"unencodable record type: {type(record)}")
    payload = asdict(record)
    # Must survive strict JSON exactly: NaN/Infinity are not JSON
    # (allow_nan=False) and a lone surrogate cannot encode to UTF-8
    # wire bytes; both passed the old round-trip and would only fail
    # mid-demo on the live transport (probe 2026-12-24).
    try:
        wire = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        wire.encode("utf-8")
        return json.loads(wire)
    except (TypeError, ValueError, UnicodeEncodeError) as e:
        raise TransportError(f"record is not JSON-safe: {e}") from e


# Field types a payload must carry. Keys alone were checked before, so
# a malformed live response (text=123, shared="false" -- truthy, which
# would silently publish a private memory) was handed to callers as a
# record, contradicting the response-shape validation claim above.
_STR_FIELDS = {
    MemoryItem: {"text", "source_agent", "id"},
    KnowledgeDoc: {"title", "body", "id"},
    Artifact: {"name", "content", "produced_by", "id"},
    Decision: {"agent", "question", "choice", "id"},
}
_STR_LIST_FIELDS = {
    MemoryItem: {"tags"},
    KnowledgeDoc: set(),
    Artifact: set(),
    Decision: {"evidence", "memory_ids_used"},
}
_NUM_FIELDS = {
    MemoryItem: {"created_at"},
    KnowledgeDoc: set(),
    Artifact: set(),
    Decision: {"confidence", "created_at"},
}


def record_from_payload(cls, payload):
    if cls not in _RECORD_FIELDS:
        raise TransportError(f"undecodable record type: {cls}")
    if type(payload) is not dict or set(payload) != _RECORD_FIELDS[cls]:
        raise TransportError(
            f"{cls.__name__} payload keys must be exactly "
            f"{sorted(_RECORD_FIELDS[cls])}")
    for name in _STR_FIELDS[cls]:
        if type(payload[name]) is not str:
            raise TransportError(
                f"{cls.__name__} payload field {name} must be a string")
    for name in _STR_LIST_FIELDS[cls]:
        if type(payload[name]) is not list or not all(
                type(v) is str for v in payload[name]):
            raise TransportError(
                f"{cls.__name__} payload field {name} must be a "
                "list of strings")
    for name in _NUM_FIELDS[cls]:
        value = payload[name]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise TransportError(
                f"{cls.__name__} payload field {name} must be a "
                "finite number")
    if cls is MemoryItem and type(payload["shared"]) is not bool:
        raise TransportError("MemoryItem payload field shared must be a bool")
    if cls is Decision and (
            type(payload["rejected"]) is not list or not all(
                type(r) is dict and set(r) == {"option", "reason"}
                and type(r["option"]) is str
                and type(r["reason"]) is str
                for r in payload["rejected"])):
        raise TransportError(
            "Decision payload field rejected must be a list of "
            "{option, reason} strings")
    try:
        return cls(**copy.deepcopy(payload))
    except TypeError as e:
        raise TransportError(f"{cls.__name__} payload refused: {e}") from e



def _prevalidate_payload(cls, record) -> dict:
    """Encode + locally validate a record BEFORE quota/transport.

    record_to_payload alone only proves JSON-safety: a blank text,
    shared="false", empty evidence or confidence=2 encoded fine, was
    charged against the quota budget and sent to the transport, and
    only then refused by the backend -- locally-detectable bad input
    burned free-tier budget (probe 2026-12-24: five bad calls, five
    turns + two memory-adds charged, five transport calls). Replay
    the record through a throwaway LocalMemoryStore (the same
    invariants the backend enforces) so refusal happens here, free.
    Decisions cite memories the throwaway store cannot hold, so seed
    each cited id as a shared stub: citation existence/governance is
    the backend's call, every other decision invariant is checked.
    """
    payload = record_to_payload(record)
    decoded = record_from_payload(cls, payload)
    probe = LocalMemoryStore()
    if cls is MemoryItem:
        probe.add_memory(decoded)
    elif cls is KnowledgeDoc:
        probe.add_knowledge(decoded)
    elif cls is Artifact:
        probe.add_artifact(decoded)
    elif cls is Decision:
        _require_str(decoded.agent, "decision agent", identity=True)
        if len(decoded.memory_ids_used) > 1000:
            raise ValueError(
                "decision memory_ids_used must reference stored memories")
        for mid in dict.fromkeys(decoded.memory_ids_used):
            probe.add_memory(MemoryItem(
                id=mid, text="prevalidation citation stub",
                source_agent=decoded.agent, shared=True, created_at=0))
        probe.record_decision(decoded)
    return payload

class Transport(Protocol):
    def call(self, operation: str, payload: dict) -> dict: ...


class FakeMekoTransport:
    """In-process fake datapack for local proof. NOT Meko, no network.

    Dispatches each operation through the codec into a LocalMemoryStore,
    so governance (owner-scoped private memory, promotion gate, decision
    invariants) is exercised exactly as the live datapack must enforce
    it. ``calls`` logs operation names only -- never payloads or secrets.
    """

    def __init__(self, backend: LocalMemoryStore | None = None) -> None:
        self._backend = backend if backend is not None else LocalMemoryStore()
        self.calls: list[str] = []

    def call(self, operation: str, payload: dict) -> dict:
        if operation not in OPERATIONS:
            raise TransportError(f"unknown operation: {operation!r}")
        if type(payload) is not dict:
            raise TransportError("payload must be a dict")
        self.calls.append(operation)
        b = self._backend
        if operation == "add_memory":
            return {"id": b.add_memory(
                record_from_payload(MemoryItem, payload["record"]))}
        if operation == "search_memories":
            hits = b.search_memories(payload["query_terms"],
                                     shared_only=payload["shared_only"],
                                     requester=payload["requester"])
            return {"records": [record_to_payload(m) for m in hits]}
        if operation == "promote_memory":
            b.promote_memory(payload["memory_id"])
            return {"ok": True}
        if operation == "add_knowledge":
            return {"id": b.add_knowledge(
                record_from_payload(KnowledgeDoc, payload["record"]))}
        if operation == "search_knowledge":
            hits = b.search_knowledge(payload["query_terms"])
            return {"records": [record_to_payload(d) for d in hits]}
        if operation == "add_artifact":
            return {"id": b.add_artifact(
                record_from_payload(Artifact, payload["record"]))}
        if operation == "record_decision":
            return {"id": b.record_decision(
                record_from_payload(Decision, payload["record"]))}
        if operation == "decisions":
            return {"records": [record_to_payload(d) for d in b.decisions()]}
        if operation == "artifacts":
            return {"records": [record_to_payload(a) for a in b.artifacts()]}
        if operation == "shared_memories":
            return {"records": [record_to_payload(m)
                                for m in b.shared_memories()]}
        raise TransportError(f"unhandled operation: {operation!r}")


class MekoAdapterStore:
    """MemoryStore protocol over any transport, budget-charged per call."""

    def __init__(self, transport: Transport, datapack_id: str,
                 budget: QuotaBudget | None = None) -> None:
        # Identity rules, not just non-blank: a padded datapack_id
        # ("  dp-1\n", e.g. pasted from a dashboard) was stored and
        # sent verbatim, addressing a different (or no) datapack
        # than the one the operator named -- the same padded-
        # identity split _require_str refuses for every record id
        # (probe 2026-12-24).
        try:
            _require_str(datapack_id, "datapack_id", identity=True)
        except ValueError as e:
            raise TransportError(str(e)) from e
        self._transport = transport
        self.datapack_id = datapack_id
        self.budget = budget if budget is not None else QuotaBudget()
        # Meko MCP has artifact_put/get but no artifact list tool
        # (verified local 1.20261215.0, 2026-12-23). The live
        # transport now indexes each artifact as a memory record in
        # the datapack and lists by reading that index back, so
        # listing is cross-session server state. Session tracking
        # remains only as a fallback for transports that still raise
        # "no MCP list tool"; it is never faked as a server readback.
        self._session_artifacts: list[Artifact] = []

    def _call(self, operation: str, payload: dict) -> dict:
        self.budget.charge(operation)  # refuse before spending, not after
        body = {"datapack_id": self.datapack_id, **payload}
        response = self._transport.call(operation, body)
        if type(response) is not dict:
            raise TransportError(
                f"{operation} response must be a dict, got "
                f"{type(response).__name__}")
        return response

    @staticmethod
    def _id_of(operation: str, response: dict, expected: str) -> str:
        rid = response.get("id")
        # A blank/padded id ("  \n") passed the old truthiness check
        # and was handed to callers as the record's identity: it can
        # never be cited by promote_memory/memory_ids_used, which
        # refuse padded identities, so the write looked stored but
        # was unreferenceable (probe 2026-12-24). Same identity
        # rules as every other id in the store.
        try:
            _require_str(rid, f"{operation} response id", identity=True)
        except ValueError as e:
            raise TransportError(str(e)) from e
        # A well-formed but DIFFERENT id (server hash / memory id)
        # was handed back as the record's identity while readback
        # (decisions/artifacts/search) carries the record's own id:
        # callers citing the returned id cite nothing stored, and
        # add_artifact's session listing disagreed with its return
        # value (probe 2026-12-24). LocalMemoryStore returns the
        # record id; every transport must too.
        if rid != expected:
            raise TransportError(
                f"{operation} response id {rid!r} does not match "
                f"record id {expected!r}")
        return rid

    @staticmethod
    def _records_of(operation: str, response: dict, cls) -> list:
        records = response.get("records")
        if type(records) is not list:
            raise TransportError(f"{operation} response missing records list")
        decoded = [record_from_payload(cls, r) for r in records]
        # Shape is not validity: record_from_payload checks field
        # types only, so an over-returning/malformed backend delivered
        # records the store itself would never hold -- blank memory
        # text, a decision with empty evidence and confidence=2, the
        # same id twice (probe 2026-12-24) -- straight to agents and
        # the audit page. Replay the batch through a throwaway
        # LocalMemoryStore (the outgoing _prevalidate_payload mirror):
        # one store for the whole response, so duplicate ids within
        # the batch are refused too. Decision citations are stubbed
        # shared, as in _prevalidate_payload: citation existence is
        # the backend's call, every other invariant is checked here.
        probe = LocalMemoryStore()
        stubbed: set = set()
        try:
            for record in decoded:
                if cls is MemoryItem:
                    probe.add_memory(record)
                elif cls is KnowledgeDoc:
                    probe.add_knowledge(record)
                elif cls is Artifact:
                    probe.add_artifact(record)
                elif cls is Decision:
                    _require_str(record.agent, "decision agent",
                                 identity=True)
                    if len(record.memory_ids_used) > 1000:
                        raise ValueError(
                            "decision memory_ids_used must reference "
                            "stored memories")
                    for mid in dict.fromkeys(record.memory_ids_used):
                        if _identity_key(mid) in stubbed:
                            continue
                        probe.add_memory(MemoryItem(
                            id=mid,
                            text="incoming validation citation stub",
                            source_agent=record.agent, shared=True,
                            created_at=0))
                        stubbed.add(_identity_key(mid))
                    probe.record_decision(record)
        except ValueError as e:
            raise TransportError(
                f"{operation} response record refused: {e}") from e
        return decoded

    def add_memory(self, item: MemoryItem) -> str:
        return self._id_of("add_memory", self._call(
            "add_memory", {"record": _prevalidate_payload(MemoryItem, item)}),
            item.id)

    def search_memories(self, query_terms, shared_only=False,
                        requester=None) -> list[MemoryItem]:
        # Validate before _call charges quota: a bare-string query or
        # shared_only="false" is locally detectable and must not burn
        # a turn or reach the transport (probe 2026-12-24).
        terms = _validate_query_terms(query_terms)
        if type(shared_only) is not bool:
            raise ValueError("shared_only must be a bool")
        if requester is not None:
            _require_str(requester, "requester", identity=True)
        hits = self._records_of("search_memories", self._call(
            "search_memories",
            {"query_terms": terms,
             "shared_only": shared_only, "requester": requester}),
            MemoryItem)
        # Enforce the store's visibility rule at this boundary too,
        # not only in the transport: an over-returning backend
        # (semantic search merging unpromoted records, a foreign
        # datapack read) handed another agent's private memory to
        # shared_only / non-owner callers, bypassing promote
        # governance (probe 2026-12-24). Same rule as
        # LocalMemoryStore.search_memories: shared, or the
        # requester's own private notes.
        return [m for m in hits if m.shared or (
            not shared_only and requester is not None
            and _identity_key(requester)
            == _identity_key(m.source_agent))]

    def promote_memory(self, memory_id: str) -> None:
        _require_str(memory_id, "memory id", identity=True)
        response = self._call("promote_memory", {"memory_id": memory_id})
        if response.get("ok") is not True:
            raise TransportError("promote_memory response missing ok=true")

    def add_knowledge(self, doc: KnowledgeDoc) -> str:
        return self._id_of("add_knowledge", self._call(
            "add_knowledge",
            {"record": _prevalidate_payload(KnowledgeDoc, doc)}), doc.id)

    def search_knowledge(self, query_terms) -> list[KnowledgeDoc]:
        terms = _validate_query_terms(query_terms)
        return self._records_of("search_knowledge", self._call(
            "search_knowledge", {"query_terms": terms}), KnowledgeDoc)

    def add_artifact(self, artifact: Artifact) -> str:
        rid = self._id_of("add_artifact", self._call(
            "add_artifact",
            {"record": _prevalidate_payload(Artifact, artifact)}),
            artifact.id)
        # Copy: mutating the caller's artifact after add must not
        # rewrite the session fallback listing (probe 2026-12-24).
        self._session_artifacts.append(copy.deepcopy(artifact))
        return rid

    def record_decision(self, decision: Decision) -> str:
        return self._id_of("record_decision", self._call(
            "record_decision",
            {"record": _prevalidate_payload(Decision, decision)}),
            decision.id)

    def decisions(self) -> list[Decision]:
        return self._records_of("decisions", self._call("decisions", {}),
                                Decision)

    def artifacts(self) -> list[Artifact]:
        try:
            return self._records_of(
                "artifacts", self._call("artifacts", {}), Artifact)
        except TransportError as e:
            if "no MCP list tool" not in str(e):
                raise
            return copy.deepcopy(self._session_artifacts)

    def shared_memories(self) -> list[MemoryItem]:
        records = self._records_of("shared_memories",
                                    self._call("shared_memories", {}),
                                    MemoryItem)
        # The operation returns the promoted set, but a promoted
        # record's stored flag can still read shared=False (the
        # live transport's search path already rewrites it for
        # promoted ids). Normalize so callers never see a
        # "shared" memory claiming to be private.
        for record in records:
            record.shared = True
        return records
