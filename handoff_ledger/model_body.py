"""Model-body swap seam: prove the agent contract survives an LLM body.

The judged product is the context layer, so the demo agents are
deterministic rule bodies. This module pins the contract a real LLM
body must satisfy -- read shared context first, propose a choice WITH
evidence and rejected alternatives, let the store refuse anything
else -- and ships a deterministic ScriptedModelBody (explicitly NOT
an LLM) that exercises the same path an LLM adapter would: prompt
assembly from shared memories in, structured proposal out, decision
trace recorded by the store. Swapping in a live model changes only
`propose()`; the trace format, governance and audit page do not move.

An LLM adapter would implement ModelBody.propose by sending
`context` to the model and parsing its structured reply; a reply
missing evidence/rejected options is refused by record_decision,
exactly as the tests here demonstrate with a broken body.
"""
from __future__ import annotations

from typing import Protocol

from .memory_store import MemoryStore
from .models import Decision


class ModelBody(Protocol):
    def propose(self, context: dict) -> dict:
        """Return {choice, evidence, rejected, confidence} for the
        question in context, citing only memories in context."""
        ...


class ScriptedModelBody:
    """Deterministic stand-in for an LLM body -- not a model.

    It 'reasons' by keyword over the shared memories it was given,
    which is enough to prove the contract: context in, auditable
    proposal out, no side channel into the store.
    """

    def propose(self, context: dict) -> dict:
        shared = context["shared_memories"]
        hits = [m for m in shared
                if any(t in m["text"].lower()
                       for t in context["question"].lower().split())]
        if hits:
            return {
                "choice": "apply shared precedent",
                "evidence": [f"shared memory {h['id']}: {h['text']}"
                             for h in hits],
                "rejected": [{"option": "decide from scratch",
                              "reason": "shared precedent already covers "
                                        "this; re-deciding loses the audit "
                                        "trail"}],
                "confidence": 0.9,
                "memory_ids_used": [h["id"] for h in hits],
            }
        return {
            "choice": "escalate: no shared precedent",
            "evidence": ["no shared memory matched the question"],
            "rejected": [{"option": "guess from private notes",
                          "reason": "private memory is owner-scoped; "
                                    "promotion is the only gate into "
                                    "shared context"}],
            "confidence": 0.5,
            "memory_ids_used": [],
        }


class ModelBackedAgent:
    """An agent whose body is swappable; the contract is not."""

    def __init__(self, name: str, body: ModelBody) -> None:
        self.name = name
        self.body = body

    def run(self, store: MemoryStore, question: str) -> Decision:
        shared = store.shared_memories()
        context = {
            "agent": self.name,
            "question": question,
            "shared_memories": [
                {"id": m.id, "text": m.text, "tags": list(m.tags)}
                for m in shared],
        }
        proposal = self.body.propose(context)
        if type(proposal) is not dict:
            raise ValueError("model body must return a proposal dict")
        try:
            decision = Decision(
                agent=self.name,
                question=question,
                choice=proposal["choice"],
                evidence=proposal["evidence"],
                rejected=proposal["rejected"],
                memory_ids_used=proposal.get("memory_ids_used", []),
                confidence=proposal["confidence"],
            )
        except KeyError as e:
            raise ValueError(
                f"model proposal missing required field: {e}") from e
        # The store is the gate: no evidence / no rejected options /
        # citing inaccessible memory -> refused, whoever the body is.
        store.record_decision(decision)
        return decision
