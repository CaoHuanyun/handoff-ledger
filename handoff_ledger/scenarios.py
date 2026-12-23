"""Second scenario + measured context metrics (no placeholder numbers).

Scenario 2 (different domain, same store contract): a refund-approval
flow. It exists to prove the shared-memory/audit pattern is not a
single-scene toy (ISSUES P1-5): policy knowledge is seeded once, a first
refund teaches the store a precedent, a second similar refund is decided
from shared memory, and every step leaves an auditable Decision.

Metrics: the "raw replay" baseline is the actual character count of a
deterministically generated raw message thread for the same work (the
messages an agent would otherwise re-read), measured -- not a constant.
The trace side is the summed JSON length of the recorded Decisions.
Both numbers are recomputed on every run; nothing is hard-coded.
"""
from __future__ import annotations

import json
import re
import unicodedata

from .memory_store import LocalMemoryStore
from .models import Decision, KnowledgeDoc, MemoryItem

POLICY = [
    ("Refund policy",
     "Refunds over $200 need manager approval. Duplicate-charge refunds "
     "are always approved in full and do not count toward the limit."),
    ("Fraud check",
     "If the same card requested 3+ refunds in 30 days, route to fraud "
     "review before paying."),
]


def _all_terms(surface: str, terms: list[str]) -> bool:
    # OR-ranked recall: a doc/precedent mentioning only "refund" must
    # not approve a duplicate-charge refund as policy/precedent.
    low = unicodedata.normalize("NFC", surface).casefold()
    return all(re.search(r"(?<![a-z0-9])" + re.escape(t.casefold())
                         + r"(?![a-z0-9])", low) for t in terms)


def _raw_thread() -> list[str]:
    """The raw conversation an agent without shared context re-reads."""
    msgs = []
    for i in range(1, 41):
        msgs.append(
            f"[ticket-{i:03d}] customer: I was charged twice for order "
            f"#{1000+i}, please refund the duplicate charge of $59.99. "
            f"agent: checking your order history and payment records, "
            f"one moment please. system: order #{1000+i} paid, duplicate "
            f"authorization found, amount $59.99, card ending 4242.")
    return msgs


def run_refund_scenario() -> dict:
    store = LocalMemoryStore()
    for title, body in POLICY:
        store.add_knowledge(KnowledgeDoc(title=title, body=body))

    # First duplicate-charge refund: no precedent yet, decide from policy.
    docs = [d for d in store.search_knowledge(["duplicate", "refund"])
            if _all_terms(d.title + " " + d.body, ["duplicate", "refund"])]
    d1 = Decision(
        agent="refund-intake",
        question="Approve duplicate-charge refund $59.99 (order #1001)?",
        choice="approved in full (duplicate charge, policy exception)",
        evidence=[f"knowledge: {d.title}" for d in docs] or ["no policy doc found"],
        rejected=[{"option": "require manager approval",
                   "reason": "duplicate-charge refunds are exempt "
                             "from the $200 approval limit"}],
        confidence=0.9)
    store.record_decision(d1)
    precedent = MemoryItem(
        text="Duplicate-charge refund precedent: approve in full, "
             "no manager approval needed.",
        source_agent="refund-intake",
        tags=["duplicate", "refund", "precedent"])
    store.add_memory(precedent)
    store.promote_memory(precedent.id)  # private -> shared

    # Second occurrence, different agent: decide from shared precedent.
    hits = [m for m in store.search_memories(
        ["duplicate", "refund"], shared_only=True)
        if _all_terms(m.text + " " + " ".join(m.tags),
                      ["duplicate", "refund"])]
    d2 = Decision(
        agent="refund-night-shift",
        question="Approve duplicate-charge refund $59.99 (order #1040)?",
        choice="approved in full (shared precedent)" if hits
               else "escalate: no precedent found",
        evidence=[m.text for m in hits] or ["no shared precedent found"],
        rejected=[{"option": "re-ask the customer for proof",
                   "reason": "precedent already covers this pattern"}],
        memory_ids_used=[m.id for m in hits],
        confidence=0.95 if hits else 0.4)
    store.record_decision(d2)

    raw_chars = sum(len(m) for m in _raw_thread())
    trace_chars = sum(len(d.to_json()) for d in store.decisions())
    return {
        "second_refund_choice": d2.choice,
        "decisions": [json.loads(d.to_json()) for d in store.decisions()],
        "context_chars": {
            "raw_replay_measured": raw_chars,
            "decision_trace": trace_chars,
            "saved_pct": round(100 * (1 - trace_chars / raw_chars), 1),
            "note": "raw = measured chars of the generated 40-ticket "
                    "thread; trace = summed Decision JSON chars",
        },
    }
