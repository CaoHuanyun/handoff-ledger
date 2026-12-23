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
from dataclasses import asdict, dataclass, field
from typing import Protocol

from .memory_store import LocalMemoryStore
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
    # Must survive JSON exactly; lone surrogates / non-JSON values are
    # refused here, not discovered mid-demo on the live transport.
    try:
        return json.loads(json.dumps(payload, ensure_ascii=False))
    except (TypeError, ValueError) as e:
        raise TransportError(f"record is not JSON-safe: {e}") from e


def record_from_payload(cls, payload):
    if cls not in _RECORD_FIELDS:
        raise TransportError(f"undecodable record type: {cls}")
    if type(payload) is not dict or set(payload) != _RECORD_FIELDS[cls]:
        raise TransportError(
            f"{cls.__name__} payload keys must be exactly "
            f"{sorted(_RECORD_FIELDS[cls])}")
    try:
        return cls(**copy.deepcopy(payload))
    except TypeError as e:
        raise TransportError(f"{cls.__name__} payload refused: {e}") from e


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
        if not isinstance(datapack_id, str) or not datapack_id.strip():
            raise TransportError("datapack_id must be a non-empty string")
        self._transport = transport
        self.datapack_id = datapack_id
        self.budget = budget if budget is not None else QuotaBudget()
        # Meko MCP has artifact_put/get but no artifact list tool
        # (verified local 1.20261215.0, 2026-12-23): artifacts added
        # through this store are tracked session-side so artifacts()
        # works end-to-end; cross-session listing stays an upstream
        # gap, stated in README, never faked as a server readback.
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
    def _id_of(operation: str, response: dict) -> str:
        rid = response.get("id")
        if type(rid) is not str or not rid:
            raise TransportError(f"{operation} response missing string id")
        return rid

    @staticmethod
    def _records_of(operation: str, response: dict, cls) -> list:
        records = response.get("records")
        if type(records) is not list:
            raise TransportError(f"{operation} response missing records list")
        return [record_from_payload(cls, r) for r in records]

    def add_memory(self, item: MemoryItem) -> str:
        return self._id_of("add_memory", self._call(
            "add_memory", {"record": record_to_payload(item)}))

    def search_memories(self, query_terms, shared_only=False,
                        requester=None) -> list[MemoryItem]:
        return self._records_of("search_memories", self._call(
            "search_memories",
            {"query_terms": list(query_terms) if type(query_terms)
             in (list, tuple) else query_terms,
             "shared_only": shared_only, "requester": requester}),
            MemoryItem)

    def promote_memory(self, memory_id: str) -> None:
        response = self._call("promote_memory", {"memory_id": memory_id})
        if response.get("ok") is not True:
            raise TransportError("promote_memory response missing ok=true")

    def add_knowledge(self, doc: KnowledgeDoc) -> str:
        return self._id_of("add_knowledge", self._call(
            "add_knowledge", {"record": record_to_payload(doc)}))

    def search_knowledge(self, query_terms) -> list[KnowledgeDoc]:
        return self._records_of("search_knowledge", self._call(
            "search_knowledge",
            {"query_terms": list(query_terms) if type(query_terms)
             in (list, tuple) else query_terms}), KnowledgeDoc)

    def add_artifact(self, artifact: Artifact) -> str:
        rid = self._id_of("add_artifact", self._call(
            "add_artifact", {"record": record_to_payload(artifact)}))
        self._session_artifacts.append(artifact)
        return rid

    def record_decision(self, decision: Decision) -> str:
        return self._id_of("record_decision", self._call(
            "record_decision", {"record": record_to_payload(decision)}))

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
            return list(self._session_artifacts)

    def shared_memories(self) -> list[MemoryItem]:
        return self._records_of("shared_memories",
                                self._call("shared_memories", {}),
                                MemoryItem)
