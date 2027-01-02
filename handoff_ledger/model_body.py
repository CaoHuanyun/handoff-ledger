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

OpenAICompatibleBody is that adapter (stdlib urllib, env-configured,
strict-JSON reply); a reply missing evidence/rejected options is
refused before anything is recorded. It is exercised offline with a
fake transport in tests; a live model run still needs an API key in
env and is not claimed until it happens.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
import urllib.request
from typing import Callable, Protocol

from .memory_store import MemoryStore, _require_str
from .models import Decision


MAX_RESPONSE_BYTES = 8 * 1024 * 1024


def _strict_loads(text):
    """Strict JSON for LLM wire data (same class as meko_live).

    The prompt demands strict JSON, but json.loads silently keeps the
    LAST duplicate key -- {"choice":"escalate","choice":"approve"}
    recorded approve while a first-wins reader sees escalate -- and
    accepts bare NaN/Infinity and overflowing floats (1e999 -> inf)
    in evidence/extra fields. An ambiguous proposal is refused whole,
    nothing recorded. Raises ValueError, like json.loads.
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


class ModelBody(Protocol):
    def propose(self, context: dict) -> dict:
        """Return {choice, evidence, rejected, confidence} for the
        question in context, citing only memories in context."""
        ...


_STOPWORDS = frozenset(
    "a an the and or but if then else when while of at by for with "
    "about into through after over between out against during "
    "without before under around among is are was were be been "
    "being am do does did done have has had having can could "
    "should would shall will may might must i you he she it we "
    "they me him her us them my your his its our their this that "
    "these those what which who whom how why where on in to from "
    "as so than too very not no yes".split())


def _fit(text: str, limit: int = 10000) -> str:
    # Same overflow class agents._fit fixed for rule agents, missed
    # here: the store caps question/evidence at 10,000 chars, so a
    # near-cap shared memory wrapped as "shared memory <id>: <text>"
    # (or a >10k question) was refused at record_decision and the
    # whole model-backed run crashed recording nothing (probe).
    # Truncate with an explicit marker; the full memory stays in the
    # store under its cited id.
    if len(text) <= limit:
        return text
    marker = " ...[truncated]"
    return text[:limit - len(marker)] + marker


def _content_tokens(text: str) -> set[str]:
    """Content words of `text`: NFKC/casefolded word tokens minus
    stopwords, with a light plural fold (refunds->refund,
    policies->policy). Whole tokens only -- the previous substring
    match applied a precedent on stopword overlap alone ("delete
    the database?" vs a memory containing "the") and on substrings
    ("art" inside "started"), stretching precedents the contract
    says never to stretch; it also missed "checkout?" because the
    punctuation rode along in the token (probe)."""
    tokens = set()
    for tok in re.findall(r"[^\W_]+",
                          unicodedata.normalize("NFKC", text).casefold(),
                          flags=re.UNICODE):
        if tok in _STOPWORDS:
            continue
        # Probe 2027-01-02 05:03: -ses plurals of -se stems
        # (cases/responses/databases) folded to cas/respons/
        # databas and missed their singulars, alias folded to
        # alia beside aliases->alias, and invariant "news"
        # folded to "new", stretching a precedent on a false
        # overlap. -ses spelling is ambiguous (cases = case+s,
        # aliases = alias+es), so emit both candidate stems;
        # the non-word candidate (cas/alia) cannot false-hit a
        # real singular, and each real singular hits its own.
        # Probe 2027-01-02 05:40: irregular plurals
        # (children/men/women/feet/teeth/geese/mice/people)
        # missed their singulars under the suffix folds below
        # (children->children, men->men) and shared precedents
        # were abstained on. Map them to the singular; the map
        # is closed, so distinct tokens (human vs men->man)
        # cannot false-hit.
        irregular = {"children": "child", "men": "man",
                     "women": "woman", "feet": "foot",
                     "teeth": "tooth", "geese": "goose",
                     "mice": "mouse", "people": "person"}
        if tok in irregular:
            tok = irregular[tok]
        elif len(tok) > 5 and tok.endswith("men"):
            # Probe 2027-01-02 06:10: -men compound plurals
            # (firemen/policemen) missed fireman/policeman;
            # only bare men/women were in the irregular map.
            # Emit the -man candidate and keep the original;
            # for non-plural -men words (specimen) the
            # candidate is a non-word (speciman) that cannot
            # false-hit a real singular.
            tokens.add(tok[:-2] + "an")
        elif len(tok) > 4 and tok.endswith("ves"):
            # Probe 2027-01-02 05:48: -ves plurals (lives/
            # knives/wolves/leaves/shelves/halves) folded to
            # live/knive/wolve/leave/shelve/halve and missed
            # life/knife/wolf/leaf/shelf/half. Emit both -fe
            # and -f candidates (the wrong one is a non-word
            # for each real pair) and keep the -ve stem, so
            # regular -ves verbs (gives->give) still hit.
            tokens.add(tok[:-3] + "fe")
            tokens.add(tok[:-3] + "f")
            tok = tok[:-1]
        elif len(tok) > 4 and tok.endswith("oes"):
            # Probe 2027-01-02 05:51: -oes plurals (potatoes/
            # heroes/echoes/tomatoes) folded to potatoe/heroe/
            # echoe/tomatoe and missed potato/hero/echo/tomato.
            # Emit the -o candidate and keep the -oe stem, so
            # regular -oes words (shoes->shoe) still hit; the
            # wrong candidate (sho) is a non-word.
            tokens.add(tok[:-2])
            tok = tok[:-1]
        elif len(tok) > 5 and tok.endswith("ices"):
            # Probe 2027-01-02 06:03: -ices plurals (indices/
            # matrices/vertices/appendices) folded to indice/
            # matrice/vertice/appendice and missed index/
            # matrix/vertex/appendix. Emit both -ex and -ix
            # candidates (the wrong one is a non-word for each
            # real pair) and keep the -ice stem, so regular
            # -ices words (prices->price) still hit.
            tokens.add(tok[:-4] + "ex")
            tokens.add(tok[:-4] + "ix")
            tok = tok[:-1]
        elif tok in ("news", "series", "species"):
            pass
        elif len(tok) > 4 and tok.endswith("ies"):
            # Probe 2027-01-02 06:06: -ies is ambiguous --
            # policies = policy+ies but movies/cookies =
            # movie/cookie+s, which folded to movy/cooky and
            # missed their singulars. Emit the -ie candidate
            # too; for -y stems it is a non-word (policie)
            # that cannot false-hit a real singular.
            tokens.add(tok[:-1])
            tok = tok[:-3] + "y"
        elif len(tok) > 3 and tok.endswith(("ses", "xes", "zes",
                                            "ches", "shes")):
            tokens.add(tok[:-2])
            # Probe 2027-01-02 05:25: -sis/-ses irregular
            # plurals (analyses/crises/theses) missed their
            # singulars (analysis/crisis/thesis, which stay
            # unfolded via the -is guard below). Emit the -is
            # candidate too; for regular -ses words it is a
            # non-word (casis/aliasis) that cannot false-hit.
            if tok.endswith("ses"):
                tokens.add(tok[:-2] + "is")
            tok = tok[:-1]
        elif len(tok) > 3 and tok.endswith("s") \
                and not tok.endswith(("ss", "us", "is", "as")):
            tok = tok[:-1]
        tokens.add(tok)
    return tokens


class ScriptedModelBody:
    """Deterministic stand-in for an LLM body -- not a model.

    It 'reasons' by content-word overlap over the shared memories
    it was given, which is enough to prove the contract: context
    in, auditable proposal out, no side channel into the store.
    Stopword-only or substring overlap is NOT a precedent hit: it
    escalates instead of stretching the precedent.
    """

    def propose(self, context: dict) -> dict:
        shared = context["shared_memories"]
        question_tokens = _content_tokens(context["question"])
        hits = [m for m in shared
                if question_tokens & _content_tokens(m["text"])]
        if hits:
            # Store caps evidence at 100 entries: >100 matching shared
            # memories overflowed it and crashed the run the same way.
            # Cite the first 99 and say how many more matched instead
            # of silently dropping or refusing the whole decision.
            cited, omitted = hits, 0
            if len(hits) > 100:
                cited, omitted = hits[:99], len(hits) - 99
            evidence = [_fit(f"shared memory {h['id']}: {h['text']}")
                        for h in cited]
            if omitted:
                evidence.append(
                    f"...and {omitted} more shared memories matched "
                    f"({len(hits)} total; first 99 cited by id)")
            return {
                "choice": "apply shared precedent",
                "evidence": evidence,
                "rejected": [{"option": "decide from scratch",
                              "reason": "shared precedent already covers "
                                        "this; re-deciding loses the audit "
                                        "trail"}],
                "confidence": 0.9,
                "memory_ids_used": [h["id"] for h in cited],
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


class OpenAICompatibleBody:
    """Real LLM body over any OpenAI-compatible chat endpoint.

    Stdlib-only (urllib). The model sees ONLY the shared memories in
    context and must answer with strict JSON {choice, evidence,
    rejected, confidence, memory_ids_used}; anything else raises and
    nothing is recorded -- the store gate in ModelBackedAgent then
    re-checks evidence/rejected/cited-memory access. Live use needs
    LLM_BASE_URL / LLM_MODEL / LLM_API_KEY in env (key never logged
    or stored); tests inject a fake transport, so the adapter path
    is exercised offline without claiming a live model run.
    """

    def __init__(self, base_url: str, model: str, api_key: str,
                 transport: Callable | None = None,
                 timeout: float = 30.0):
        # Blank-but-truthy config passed the old truthiness check:
        # whitespace-only base_url/model/api_key (a stray space in
        # env) was accepted and only failed at request time as a
        # malformed URL / blank Bearer header / unknown model, and
        # padded values were sent verbatim (" https://x/ " ->
        # " https://x/ /chat/completions"). Non-str crashed with
        # AttributeError on .rstrip. Require non-blank strings and
        # store them stripped (probe 2026-12-24).
        cleaned = {}
        for name, value in (("base_url", base_url), ("model", model),
                            ("api_key", api_key)):
            if type(value) is not str or not value.strip():
                raise ValueError(
                    "base_url, model and api_key are required "
                    f"(non-blank strings); {name} is not")
            cleaned[name] = value.strip()
        self.base_url = cleaned["base_url"].rstrip("/")
        if not self.base_url:
            raise ValueError(
                "base_url, model and api_key are required "
                "(non-blank strings); base_url is not")
        self.model = cleaned["model"]
        self._api_key = cleaned["api_key"]
        self._transport = transport or self._http_transport
        self.timeout = timeout

    @classmethod
    def from_env(cls, transport: Callable | None = None):
        # Whitespace-only env counts as missing, named as such,
        # instead of constructing a body that fails at request time.
        missing = [k for k in ("LLM_BASE_URL", "LLM_MODEL",
                               "LLM_API_KEY")
                   if not os.environ.get(k, "").strip()]
        if missing:
            raise ValueError(
                f"missing env for live LLM body: {', '.join(missing)}")
        return cls(os.environ["LLM_BASE_URL"], os.environ["LLM_MODEL"],
                   os.environ["LLM_API_KEY"], transport=transport)

    def _http_transport(self, url, headers, payload):
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            # Bounded read: a proposal is small JSON; an unbounded
            # read() let a broken endpoint stream gigabytes into
            # memory inside the timeout (same class as meko_live).
            raw = r.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError(
                f"LLM response exceeds {MAX_RESPONSE_BYTES} bytes; "
                "refused without parsing")
        return _strict_loads(raw.decode())

    def propose(self, context: dict) -> dict:
        prompt = (
            "You are one agent in a shared-memory system. Answer the "
            "question using ONLY the shared memories below; cite them "
            "by id in memory_ids_used and evidence. If no shared "
            "precedent covers the question, escalate -- do not stretch "
            "a precedent. Reply with strict JSON only: {\"choice\": "
            "str, \"evidence\": [str], \"rejected\": [{\"option\": str, "
            "\"reason\": str}], \"confidence\": 0..1, "
            "\"memory_ids_used\": [str]}.\n"
            f"Question: {context['question']}\n"
            f"Shared memories: {json.dumps(context['shared_memories'])}")
        payload = {"model": self.model, "temperature": 0,
                   "messages": [{"role": "user", "content": prompt}]}
        headers = {"Content-Type": "application/json",
                   "Authorization": f"Bearer {self._api_key}"}
        resp = self._transport(
            f"{self.base_url}/chat/completions", headers, payload)
        try:
            content = resp["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise ValueError(f"malformed LLM response envelope: {e}")
        if not isinstance(content, str):
            # Malformed envelope must raise the documented ValueError,
            # not AttributeError from .strip() on int/None/list
            # (probe: content=123 crashed uncaught).
            raise ValueError(
                "malformed LLM response envelope: content is not text")
        text = content.strip()
        if text.startswith("```"):
            text = text.strip("`").strip()
            # ```JSON is the same fence as ```json (probe: uppercase
            # tag was refused as non-JSON).
            if text[:4].lower() == "json":
                text = text[4:].strip()
        try:
            proposal = _strict_loads(text)
        except ValueError as e:
            raise ValueError(f"LLM reply is not strict JSON: {e}")
        if type(proposal) is not dict:
            raise ValueError("LLM proposal must be a JSON object")
        for field in ("choice", "evidence", "rejected", "confidence"):
            if field not in proposal:
                raise ValueError(
                    f"LLM proposal missing required field: {field}")
        if not isinstance(proposal["evidence"], list) or \
                not isinstance(proposal["rejected"], list):
            raise ValueError("evidence/rejected must be lists")
        conf = proposal["confidence"]
        if not isinstance(conf, (int, float)) or isinstance(conf, bool) \
                or not 0 <= conf <= 1:
            raise ValueError("confidence must be a number in 0..1")
        proposal.setdefault("memory_ids_used", [])
        return proposal


class ModelBackedAgent:
    """An agent whose body is swappable; the contract is not."""

    def __init__(self, name: str, body: ModelBody) -> None:
        self.name = name
        self.body = body

    def run(self, store: MemoryStore, question: str) -> Decision:
        # Validate the locally-known fields BEFORE propose(): the
        # store gate below runs after the body, so a blank agent
        # or question spent a (possibly paid, external) model
        # call -- shared memories included in the prompt -- on a
        # decision that could never be recorded (probe). The
        # question is checked in its recorded (_fit) form so a
        # >10k question still truncates instead of refusing.
        _require_str(self.name, "decision agent", identity=True)
        _require_str(_fit(question) if type(question) is str
                     else question, "decision question")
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
                question=_fit(question) if type(question) is str
                else question,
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
