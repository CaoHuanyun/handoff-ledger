"""Core records. Every record is designed to map 1:1 onto a Meko datapack
primitive (conversation / memory / knowledge / artifact / decision trace),
so swapping the local store for Meko changes transport, not the domain."""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass, field


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


@dataclass
class MemoryItem:
    """A learned fact an agent may reuse later (Meko: memory / learning)."""
    text: str
    source_agent: str
    tags: list[str] = field(default_factory=list)
    shared: bool = False          # private until promoted to shared memory
    id: str = field(default_factory=lambda: _id("mem"))
    created_at: float = field(default_factory=time.time)


@dataclass
class KnowledgeDoc:
    """Reference material loaded into the datapack (Meko: knowledge)."""
    title: str
    body: str
    id: str = field(default_factory=lambda: _id("know"))


@dataclass
class Artifact:
    """A produced output kept with the case (Meko: artifact)."""
    name: str
    content: str
    produced_by: str
    id: str = field(default_factory=lambda: _id("art"))

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.content.encode()).hexdigest()


@dataclass
class Decision:
    """One auditable choice (Meko: decision trace).

    The audit story lives here: what was decided, on what evidence, what
    was rejected and why, and which memories were consulted. A later agent
    (or a human reviewer) must be able to reconstruct the reasoning
    without re-reading the whole conversation.
    """
    agent: str
    question: str
    choice: str
    evidence: list[str] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)  # {option, reason}
    memory_ids_used: list[str] = field(default_factory=list)
    confidence: float = 0.0
    id: str = field(default_factory=lambda: _id("dec"))
    created_at: float = field(default_factory=time.time)

    def to_json(self) -> str:
        # Strict JSON only: the default encoder emits bare NaN/Infinity
        # for non-finite confidence/created_at, which Python's parser
        # tolerates but strict parsers (JS JSON.parse, other languages)
        # reject -- the audit export would be unreadable exactly where
        # it is meant to be replayed. Fail loudly instead (same class
        # as the Meko codec's allow_nan=False).
        return json.dumps(asdict(self), ensure_ascii=False,
                          sort_keys=True, allow_nan=False)
