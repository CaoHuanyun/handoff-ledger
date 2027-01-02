"""Static audit page: render a demo result dict as one self-contained
HTML file (no JS, no external assets) so a reviewer can see each
decision, its provenance (id / created_at / memories consulted), its
evidence and rejected options without running anything. Rendering is
bounded (latest 100 decisions, per-field and per-list caps with exact
omitted counts; the full trace stays in the JSON export / store) --
two max-size decisions alone rendered 6.0M chars in 2.5s unbounded.
All interpolated text is HTML-escaped."""
from __future__ import annotations

import html
import math
import re
import time
import unicodedata
from datetime import datetime, timezone

from .agents import _fit, _one_line
from .memory_store import _fold_diacritics, _require_str


def _clean(value) -> str:
    # html.escape stops markup injection, not display spoofing: bidi
    # overrides / control chars in stored text can visually reorder
    # the audit page. Strip Cc/Cf (newlines become spaces) first.
    value = re.sub(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|"
                   r"\][^\x07\x1b]*(?:\x07|\x1b\\))", "", str(value))
    # Zl/Zp are line breaks in the browser too; Co renders as tofu.
    # Cs (lone surrogates from a hand-edited export -- the store
    # refuses them at write, the audit page tolerates hand edits)
    # makes the whole page unencodable as UTF-8, crashing print /
    # file write instead of rendering (probe).
    kept = (" " if c in "\n\r\t\u2028\u2029" else c for c in value
            if c in "\n\r\t\u2028\u2029"
            or (unicodedata.category(c) not in ("Cc", "Cf", "Co", "Cn", "Cs", "Me")
                and c not in "\u115f\u1160\u17b4\u17b5\u034f"
                              "\u180b\u180c\u180d\u180f\u2800\U00016fe4\u3164\uffa0"
                and not "\ufe00" <= c <= "\ufe0f"
                and not "\U000e0100" <= c <= "\U000e01ef"
                and not "\U0001d173" <= c <= "\U0001d182"))
    # Zalgo: identity fields cap combining-mark runs at three, but
    # content fields do not -- "approved" + 200 acutes stored cleanly
    # and rendered as one obscured glyph stack on the audit page
    # (probe). Cap the displayed run at three, same as identity;
    # the full text stays in the JSON export.
    out, run = [], 0
    for c in kept:
        run = run + 1 if unicodedata.category(c).startswith("M") else 0
        if run <= 3:
            out.append(c)
    return "".join(out)


def _esc(value) -> str:
    return html.escape(_clean(value))


def _fit_esc(value, limit=300) -> str:
    # Scalar-only: str() on a nested list/dict from a hand-edited
    # export materializes the whole structure before the cap can
    # truncate it (bounded page, unbounded render), and str() on a
    # >4300-digit int raises ValueError and crashes the page.
    # Non-scalars / oversized numbers get an explicit placeholder;
    # the full value stays in the JSON export.
    if value is None:
        text = ""
    elif type(value) is str:
        text = value
    elif type(value) is bool or type(value) is float:
        text = str(value)
    elif type(value) is int:
        if value.bit_length() > 4096:
            return "[oversized number omitted; full text in JSON export]"
        text = str(value)
    else:
        return "[non-scalar value omitted; full text in JSON export]"
    # Clean BEFORE the cap: truncating raw text first let 300
    # zero-width chars eat the whole cap and push the real choice
    # off the page (blank + "10 chars omitted" for a 10-char
    # visible choice, probe), and split ANSI sequences at the cap
    # boundary. The cap and omitted count now measure the text
    # the reviewer actually sees; cleaning is linear in the
    # already-parsed input, the rendered page stays bounded.
    text = _clean(text)
    if len(text) <= limit:
        return html.escape(text)
    return (html.escape(text[:limit])
            + f" ... [truncated, {len(text) - limit} chars omitted; "
              "full text in JSON export]")


def _fit_esc_or_invalid(value, limit=300) -> str:
    # The store refuses blank/invisible evidence, rejected
    # option/reason, agent/id/question/choice and artifact names;
    # a hand-edited export bypassing it rendered blank bullets,
    # headings and Q/Choice lines -- a decision with no stated
    # who/what/basis presented as normal (probe, same class as
    # invalid confidence/created_at). Non-strings are outside
    # the domain too: the store refuses agent=123/id=123 at
    # write, yet agent=True rendered "<h2>True</h2>" and memory
    # id 42 read as normal provenance (probe).
    if type(value) is not str:
        return "invalid; see JSON export"
    text = _fit_esc(value, limit)
    return text if text.strip() else "invalid; see JSON export"


def _visible(value) -> bool:
    # A field is displayable iff cleaning leaves a non-space
    # glyph. Fast path: a printable non-space ASCII char (no
    # ESC, so no ANSI sequence can swallow it) survives _clean,
    # so whole-tail validity checks over max-size lists stay
    # cheap; anything else goes through the full clean.
    if "\x1b" not in value and re.search(r"[!-~]", value):
        return True
    return bool(_clean(value).strip())


def _has_base(value) -> bool:
    # Base character, not just cleaned visibility: combining
    # marks survive _clean and strip non-empty, so a marks-only
    # scalar (brief / context_chars note) has nothing a reader
    # could read. Printable ASCII non-space outside any ANSI
    # sequence is a base character (fast path); anything else
    # checks the cleaned text for a non-mark, non-space glyph.
    if "\x1b" not in value and re.search(r"[!-~]", value):
        return True
    return any(not c.isspace()
               and not unicodedata.category(c).startswith("M")
               for c in _clean(value))


def _identity_valid(value) -> bool:
    # Canonical form too, not just length/visibility: the store
    # refuses padded / double-spaced identity (" alice ",
    # "alice  smith" are second, uncitable identities) and
    # invisible-char identity ("alice\u200bsmith"), yet the page
    # quoted all three as normal provenance -- the zero-width
    # one rendered cleaned as a clean-looking "alicesmith"
    # (probe, same class as over-cap identity). _clean(value)
    # == value rejects anything display-cleaning would alter.
    # The store's identity domain is wider still: mixed-script
    # homoglyph ("<CYRILLIC A>lice" renders as "alice"),
    # fullwidth compatibility form, token starting with a
    # combining mark and small-capital lookalike are refused
    # at write as second owner identities, yet the page quoted
    # each verbatim as normal provenance (probe). Delegate
    # non-ASCII identity to the store's own check so the page
    # can never quote an identity the store would refuse;
    # printable-ASCII canonical identity takes the fast path
    # (tail checks over max-size lists stay cheap).
    if type(value) is not str or len(value) > 128 \
            or not _visible(value) \
            or value != " ".join(value.split()) \
            or _clean(value) != value:
        return False
    if value.isascii():
        return True
    try:
        _require_str(value, "identity", identity=True)
    except ValueError:
        return False
    return True


def _content_valid(value) -> bool:
    # Same delegation as identity: the store's content domain
    # is wider than type/length/cleaned-visibility -- content
    # with a lone surrogate (unencodable) or combining marks
    # only (no base character) is refused at write, yet the
    # page rendered "approved<surrogate>" cleaned and a
    # marks-only choice as a normal trace (probe). Fast path:
    # a printable non-space ASCII char outside any ANSI
    # sequence is a base character the store accepts, so only
    # encodability remains; anything else delegates to the
    # store's own check.
    if type(value) is not str or len(value) > 10000:
        return False
    if "\x1b" not in value and re.search(r"[!-~]", value):
        try:
            value.encode("utf-8")
            return True
        except UnicodeEncodeError:
            return False
    try:
        _require_str(value, "content")
    except ValueError:
        return False
    return True


def _identity_or_invalid(value) -> str:
    # Identity fields (agent, decision/memory/artifact id,
    # produced_by) are capped at 128 chars by the store; the
    # page's 200-char display cap quoted a hand-edited 150-char
    # identity verbatim as the provenance tie-back key -- an
    # identity the store could never have recorded (probe,
    # same class as non-string identity). Over-cap = invalid.
    if not _identity_valid(value):
        return "invalid; see JSON export"
    return _fit_esc_or_invalid(value, 200)


def _content_or_invalid(value, limit=300) -> str:
    # Content fields (question, choice, evidence, rejected
    # option/reason, artifact name) are capped at 10000 chars
    # by the store; the page truncated a hand-edited 10001-char
    # field to 300 + omitted count and quoted it as a normal
    # trace the store could never have recorded (probe, same
    # class as over-cap identity/list counts). Over-cap =
    # invalid; exactly 10000 still renders truncated.
    # Unrecordable content (lone surrogate, marks-only) is
    # invalid too, via _content_valid's store delegation.
    if not _content_valid(value):
        return "invalid; see JSON export"
    return _fit_esc_or_invalid(value, limit)


def _norm(value):
    # Coherence norm on the displayed surface: case, whitespace
    # runs, invisible chars and compatibility forms must not make
    # "Rollback" a different option from the choice "rollback", or
    # "D1" a different decision id from "d1" (probe). Bounded slice:
    # store caps content at 10k / identity at 128 anyway.
    if type(value) is not str:
        return None
    text = value[:10001]
    # Fast path: printable ASCII is NFKC-stable and _clean-stable,
    # so the norm is just casefold + whitespace collapse. The
    # per-char _clean made whole-list tail coherence checks over
    # max-size lists cost minutes (probe: full suite 98s -> 256s).
    if re.fullmatch(r"[\x20-\x7e\t\n\r]*", text):
        return " ".join(text.casefold().split())
    # Diacritic fold matching the store norm: a hand-edited export
    # with choice "café plan" / rejected "cafe plan" is the same
    # self-contradiction record_decision refuses (probe 20:02).
    return " ".join(_fold_diacritics(unicodedata.normalize(
        "NFKC", _clean(text))).casefold().split())


def _tail_coherence_bad(keys, cap, forbidden=None) -> bool:
    # Coherence (no repeats, rejected != choice) is a whole-list
    # store invariant, but only the displayed slice was checked:
    # an 11th evidence repeating the 1st / rejected equal to the
    # choice / 21st memory repeating the 1st hid behind a clean
    # "... and 1 more omitted" (probe). A violation involving an
    # omitted-tail item makes the omitted line read invalid.
    seen = set()
    for i, key in enumerate(keys):
        if key and i >= cap and (key in seen or key == forbidden):
            return True
        if key:
            seen.add(key)
    return False


def _created_epoch(value):
    # The store pins created_at to a finite non-negative number
    # no more than 300s in the future; epoch numbers (the
    # store's format) and ISO strings (hand-edited exports)
    # both parse, anything else (bool, negative, NaN/inf,
    # oversized int, nested value, unparseable text, or a
    # future stamp beyond the store's skew allowance -- quoted
    # verbatim and sorted newest, it evicted real decisions
    # from latest-100, probe) is outside the domain: None,
    # never a timestamp.
    if type(value) is int:
        # bit_length alone is not enough: a mid-size int such as
        # 10**400 passes a 4096-bit cap yet float() overflows and
        # crashes the page (probe). Unconvertible = invalid.
        try:
            number = float(value)
        except OverflowError:
            return None
        return number if 0 <= number <= time.time() + 300 else None
    if type(value) is float and math.isfinite(value) \
            and 0 <= value <= time.time() + 300:
        return value
    if type(value) is str:
        text = value.strip()
        # A hand-edited export may quote the epoch ("1798761600")
        # or pad the ISO stamp with whitespace; both sorted as
        # oldest (-inf) and the newest decision fell out of
        # latest-100 (probe). Parse a plain numeric epoch string
        # (finite only -- "nan"/"inf"/"1e999" must not pose as
        # newest) and strip padding before the ISO parse.
        if re.fullmatch(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?",
                        text):
            number = float(text)
            return number if math.isfinite(number) \
                and 0 <= number <= time.time() + 300 else None
        try:
            # Lowercase z is valid ISO 8601 too, but fromisoformat
            # rejects it -- a newest decision stamped "...z" sorted
            # as oldest and fell out of latest-100 (probe). Normalize
            # only the trailing designator, either case.
            parsed = datetime.fromisoformat(
                re.sub(r"[zZ]$", "+00:00", text))
            # Naive ISO must not inherit the rendering machine's
            # local timezone: the same export sorted 8h apart
            # under Asia/Shanghai vs UTC, so "latest 100" depended
            # on where the page was rendered (probe). Epoch
            # created_at is UTC-based; read naive ISO as UTC too.
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            number = parsed.timestamp()
            return number if 0 <= number <= time.time() + 300 else None
        except (ValueError, OverflowError, OSError):
            return None
    return None


def _created_key(decision: dict) -> float:
    # Sort key for "latest 100": invalid created_at sorts as
    # oldest instead of crashing or posing as newest.
    epoch = _created_epoch(decision.get("created_at"))
    return epoch if epoch is not None else -math.inf


def _created_display(value) -> str:
    # Sorting tolerated invalid values as oldest, but the page
    # still quoted them verbatim -- "d1 at True" / "at nan" /
    # "at not-a-date" is a provenance claim outside the domain
    # (probe, same class as invalid confidence/sha256/counts).
    epoch = _created_epoch(value)
    if epoch is None:
        return "invalid; see JSON export"
    # A bare epoch float ("at 1798098911.229975") is provenance an
    # auditor cannot read as a time (probe); show ISO-8601 UTC first
    # and keep the exact stored value beside it for trace tie-back.
    iso = datetime.fromtimestamp(epoch, timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")
    raw = _fit_esc(value.strip() if type(value) is str else value, 200)
    # Machine-readable stamp too (probe 2027-01-01): bare ISO
    # text gave assistive tech / parsers no datetime; <time>
    # carries it, visible text unchanged. iso is strftime-built
    # from a validated epoch, so no escaping needed here.
    return f'<time datetime="{iso}">{iso}</time> (epoch {raw})'


def _confidence(value) -> str:
    # The store pins confidence to [0, 1]; the page must not quote
    # a hand-edited nan / 999 / True / "high" as "(confidence nan)"
    # -- a claim outside the domain is invalid, not a confidence
    # (probe, same class as invalid counts quoted as chars).
    # Quoted plain decimals in range are tolerated, as with counts.
    if type(value) is str and re.fullmatch(
            r"(0(\.\d+)?|1(\.0+)?|\.\d+)", value.strip()):
        value = float(value.strip())
    if type(value) in (int, float) and 0 <= value <= 1 \
            and math.isfinite(value):
        return str(value)
    return "invalid; see JSON export"


def _sha256(value) -> str:
    # Artifact.sha256 is a 64-char hex digest; the page must not
    # quote a hand-edited "not-a-hash" as "(sha256 not-a-hash)"
    # -- a provenance claim outside the domain is invalid, not
    # a hash (probe, same class as invalid confidence/counts).
    # Uppercase / padded hex is tolerated and normalized.
    if type(value) is str and re.fullmatch(
            r"[0-9a-fA-F]{64}", value.strip()):
        return value.strip().lower()
    return "invalid; see JSON export"


_DECISION_KEYS = {"agent", "question", "choice", "evidence",
                  "rejected", "memory_ids_used", "confidence",
                  "id", "created_at"}


def _decision_valid(d, id_counts) -> bool:
    # Whole-decision validity for the omitted-earlier header:
    # mirrors what the displayed slice reads invalid (identity,
    # content, confidence, created_at, list caps/coherence).
    # Extra keys are outside the export domain too (same class
    # as rejected/artifact extra keys): the export shape is
    # exactly the Decision fields, yet a hand-edited decision
    # carrying "approved_by": "ceo" rendered as a normal trace
    # and hid behind a clean omitted header (probe). Missing
    # keys keep their per-field invalid rendering.
    if set(d) - _DECISION_KEYS \
            or not _identity_valid(d.get("agent", "")) \
            or not _identity_valid(d.get("id", "")) \
            or id_counts.get(_norm(d.get("id", "")), 0) > 1 \
            or _created_epoch(d.get("created_at")) is None \
            or not _content_valid(d.get("question", "")) \
            or not _content_valid(d.get("choice", "")) \
            or _confidence(d.get("confidence", "")) \
            == "invalid; see JSON export":
        return False
    ev = d.get("evidence", [])
    if isinstance(ev, str):
        ev = [ev]
    rej = d.get("rejected", [])
    if isinstance(rej, (str, dict)):
        rej = [rej]
    mem = d.get("memory_ids_used", [])
    if isinstance(mem, str):
        mem = [mem]
    # Missing memory_ids_used is the one missing Decision key
    # that slipped clean: every other missing key reads
    # invalid per-field, but an omitted memory list rendered
    # "Memories consulted: none" -- identical to a recorded
    # empty list, asserting no memories were consulted when
    # the export does not say (probe). Missing key is
    # invalid here and in the displayed slice alike.
    if "memory_ids_used" not in d:
        return False
    if not isinstance(ev, (list, tuple)) or not 1 <= len(ev) <= 100 \
            or not all(_content_valid(e) for e in ev) \
            or len({_norm(e) for e in ev}) != len(ev):
        return False
    if not isinstance(rej, (list, tuple)) or not 1 <= len(rej) <= 100:
        return False
    opts = []
    for r in rej:
        if isinstance(r, dict):
            if set(r) != {"option", "reason"} \
                    or not _content_valid(r.get("option", "")) \
                    or not _content_valid(r.get("reason", "")):
                return False
            opts.append(_norm(r.get("option", "")))
        elif _content_valid(r):
            opts.append(_norm(r))
        else:
            return False
    if len(set(opts)) != len(opts) or _norm(d.get("choice", "")) in opts:
        return False
    return isinstance(mem, (list, tuple)) and len(mem) <= 1000 \
        and all(_identity_valid(m) for m in mem) \
        and len({_norm(m) for m in mem}) == len(mem)


def render_audit_html(result: dict) -> str:
    if not isinstance(result, dict):
        raise ValueError("audit result must be a dict with decision dicts")
    # Wrong-type containers are outside the export domain like
    # every other hand-edited field, but they crashed the whole
    # page -- decisions="x"/[123], context_chars=[] and
    # artifacts=123 raised, hiding every valid decision instead
    # of reading invalid beside them (probe; bare-string
    # containers were already tolerated). A wrong-type
    # container reads invalid; valid entries still render.
    raw_decisions = result.get("decisions", [])
    decisions_bad = not isinstance(raw_decisions, (list, tuple)) \
        or any(not isinstance(d, dict) for d in raw_decisions)
    decision_dicts = [d for d in raw_decisions
                      if isinstance(d, dict)] \
        if isinstance(raw_decisions, (list, tuple)) else []
    ctx_bad = not isinstance(result.get("context_chars", {}), dict)
    # Extra keys are outside the export domain at the top level
    # too: cli emits exactly {second_ticket_choice, decisions,
    # artifacts, brief, context_chars}, yet a hand-edited export
    # carrying "approved_by": "ceo" rendered a clean audit page
    # (probe, same class as decision/context_chars extra keys).
    # Missing keys keep their tolerated partial rendering.
    # The two scalar values are domain too: cli emits
    # second_ticket_choice as a Decision choice string and
    # brief as the handoff text, yet a hand-edited
    # second_ticket_choice=123/"" or brief={...}/""/None
    # rendered a clean page (probe, same class as top-level
    # extra keys). Present-but-non-string/blank/invisible/
    # unencodable reads invalid; missing keys keep tolerated
    # partial rendering.
    def _scalar_bad(key):
        if key not in result:
            return False
        value = result[key]
        if type(value) is not str or not _visible(value):
            return True
        # Brief length too: it does not scale with the
        # decision count -- SecondShiftAgent.brief shows the
        # latest 20 decisions/memories under per-field caps,
        # so a cli brief stays under 30000 chars however many
        # decisions exist, yet brief="x"*100000 rendered a
        # clean page (probe). Over the bound reads invalid;
        # second_ticket_choice keeps its tighter content cap.
        if key == "brief" and len(value) > 30000:
            return True
        # Base character too, not just cleaned visibility:
        # combining marks survive _clean and strip non-empty,
        # so brief="\u0301\u0301" (no base character, nothing
        # a next shift could read) rendered a clean page,
        # though marks-only content is refused by the store
        # and pinned invalid for second_ticket_choice above
        # (probe). Brief's cap is the 30000 bound above, not
        # the store content cap, so of the content domain
        # only the base-character half applies here.
        if not _has_base(value):
            return True
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return True
        return False
    # Coherence too, not just scalar domain: cli emits
    # second_ticket_choice as the choice of a decision in the
    # same export, yet a hand-edited
    # second_ticket_choice="approved-by-ceo" beside decisions
    # whose only choice is "rollback" rendered a clean page --
    # a second-ticket outcome no recorded decision made
    # (probe). Present second + non-empty decisions must match
    # some decision choice in the norm sense (omitted-earlier
    # decisions included); missing/empty decisions keep the
    # tolerated partial rendering.
    second_bad = (
        "second_ticket_choice" in result and bool(decision_dicts)
        and _norm(result["second_ticket_choice"]) not in
        {_norm(d.get("choice", "")) for d in decision_dicts})
    # Content domain too, not just coherence: second is a
    # Decision choice, which the store caps at 10000 chars
    # and refuses marks-only, yet a 10001-char or marks-only
    # second beside empty decisions (coherence vacuous)
    # rendered a clean page (probe). Present second must
    # satisfy the choice content domain.
    second_domain_bad = (
        "second_ticket_choice" in result
        and not _content_valid(result["second_ticket_choice"]))
    # Brief count coherence too, same class as second-choice
    # coherence: cli emits brief and decisions from the same
    # store, so the brief's "Decisions recorded: N" header
    # equals the exported decision count, yet a hand-edited
    # brief claiming 999 beside one exported decision rendered
    # a clean page (probe). A recorded-count line disagreeing
    # with the exported decisions reads invalid; a brief
    # without the line and empty decisions keep the tolerated
    # partial rendering. Digit-length guard before int(): a
    # near-cap brief could carry a >4300-digit count and crash
    # the parse instead of reading invalid.
    # Omitted-count arithmetic too, same header line:
    # SecondShiftAgent.brief emits the "(showing latest 20,
    # N-20 earlier omitted...)" suffix iff N > 20, yet a
    # hand-edited brief claiming 999 earlier omitted beside
    # one exported decision, or 21 recorded with no suffix,
    # rendered a clean page (probe). Suffix present iff
    # N > 20 and omitted == N - 20, else invalid.
    brief_count_bad = False
    if type(result.get("brief")) is str and decision_dicts:
        for digits, omitted in re.findall(
                r"^Decisions recorded: (\d+)"
                r"(?: \(showing latest 20, (\d+) earlier "
                r"omitted; full trace in audit export\))?",
                result["brief"], re.M):
            digits = digits.lstrip("0")
            suffix = bool(omitted)
            omitted = omitted.lstrip("0")
            if len(digits) > 19 or len(omitted) > 19:
                brief_count_bad = True
                break
            recorded = int(digits or "0")
            if recorded != len(decision_dicts) \
                    or (recorded > 20) != suffix \
                    or (suffix
                        and int(omitted or "0") != recorded - 20):
                brief_count_bad = True
                break
        # Shared-memories header arithmetic too, same class:
        # SecondShiftAgent.brief emits the "(showing latest
        # 20, N-20 earlier omitted)" suffix on that line iff
        # N > 20, yet a hand-edited brief claiming 1 shared
        # memory with 999 earlier omitted, or 21 with no/wrong
        # suffix, rendered a clean page (probe). Suffix
        # present iff N > 20 and omitted == N - 20, else
        # invalid; no-line briefs keep tolerated rendering.
        if not brief_count_bad:
            for digits, omitted in re.findall(
                    r"^Shared memories available to next shift: "
                    r"(\d+)(?: \(showing latest 20, (\d+) "
                    r"earlier omitted\))?",
                    result["brief"], re.M):
                digits = digits.lstrip("0")
                suffix = bool(omitted)
                omitted = omitted.lstrip("0")
                if len(digits) > 19 or len(omitted) > 19:
                    brief_count_bad = True
                    break
                recorded = int(digits or "0")
                if (recorded > 20) != suffix \
                        or (suffix and int(omitted or "0")
                            != recorded - 20):
                    brief_count_bad = True
                    break
        # Decision-line count too, same class: brief lists at
        # most min(N, 20) "- [agent] q -> choice (confidence
        # x)" lines, yet a hand-edited brief beside one
        # exported decision listing two decision lines (or 21
        # lines beside 21 decisions, past the latest-20 cap)
        # rendered a clean page -- a handoff listing decisions
        # the export does not carry (probe). Excess lines read
        # invalid; fewer (header-only partial briefs) render.
        if not brief_count_bad and len(re.findall(
                r"^- \[(?:[^\]\n]|\[truncated\])*\] .* -> .* \(confidence "
                r"[^)\n]*\)$",
                result["brief"], re.M)) \
                > min(len(decision_dicts), 20):
            brief_count_bad = True
        # Shared-memory line count too, same class: brief
        # lists at most min(shared, 20) "- memory: ..."
        # lines (shared[-20:]), yet a hand-edited brief
        # claiming 1 shared memory listing two memory
        # lines, or 21 lines past the latest-20 cap,
        # rendered a clean page -- a handoff listing shared
        # memories its header does not carry (probe).
        # Excess lines read invalid; at/under the cap and
        # header-only partial briefs still render.
        if not brief_count_bad:
            mem_lines = len(re.findall(r"^- memory: ",
                                       result["brief"], re.M))
            if mem_lines > 20:
                brief_count_bad = True
            else:
                for digits in re.findall(
                        r"^Shared memories available to next "
                        r"shift: (\d+)", result["brief"], re.M):
                    digits = digits.lstrip("0")
                    if len(digits) <= 19 and mem_lines \
                            > min(int(digits or "0"), 20):
                        brief_count_bad = True
                        break
        # Rejected-line count too, same class: brief lists
        # at most 3 rejected lines per shown decision plus
        # one "... and N-3 more omitted" line (only when a
        # shown decision has N > 3 rejected), yet a
        # hand-edited brief beside one exported decision
        # with one rejected option listing four rejected
        # lines, or claiming 999/0 more omitted, rendered a
        # clean page -- a handoff listing rejected
        # alternatives the export does not carry (probe).
        # Excess detail/omitted lines and omitted counts no
        # exported decision can carry read invalid; at-cap
        # and header-only partial briefs still render.
        if not brief_count_bad:
            shown = min(len(decision_dicts), 20)
            detail = len(re.findall(
                r"^    rejected: .* -- ", result["brief"],
                re.M))
            omitted_vals = re.findall(
                r"^    rejected: \.\.\. and (\d+) more "
                r"omitted$", result["brief"], re.M)
            if detail > 3 * shown \
                    or len(omitted_vals) > shown:
                brief_count_bad = True
            else:
                # Exact value too, not just the max bound: brief
                # emits exactly len(rejected)-3, yet "1 more
                # omitted" beside five rejected options (three
                # shown, two omitted) rendered a clean page
                # (probe). Each omitted line consumes one
                # exported decision's exact len(rejected)-3
                # (any decision, permissive under partial /
                # reordered briefs; multiplicity included).
                omitted_pool = {}
                for d in decision_dicts:
                    raw_rej = d.get("rejected")
                    if type(raw_rej) is list \
                            and len(raw_rej) > 3:
                        key = len(raw_rej) - 3
                        omitted_pool[key] = \
                            omitted_pool.get(key, 0) + 1
                for val in omitted_vals:
                    # Exact form too, same class as the header
                    # counts: brief emits the omitted count with
                    # no leading zeros, yet "... and 01 more
                    # omitted" beside four rejected options
                    # rendered a clean page (probe).
                    if len(val) > 1 and val.startswith("0"):
                        brief_count_bad = True
                        break
                    val = val.lstrip("0")
                    if len(val) > 19 or not val \
                            or omitted_pool.get(
                                int(val), 0) <= 0:
                        brief_count_bad = True
                        break
                    omitted_pool[int(val)] -= 1
        # Rejected omitted-line placement too, same class:
        # brief emits exactly 3 detail rejected lines and
        # only then the "... and N-3 more omitted" line, yet
        # a hand-edited brief with the omitted line directly
        # under the decision line or after one detail line
        # beside four rejected options rendered a clean page
        # (probe). An omitted line not immediately preceded
        # by 3 detail rejected lines reads invalid; the
        # canonical form still renders.
        if not brief_count_bad:
            brief_lines = result["brief"].splitlines()
            for i, line in enumerate(brief_lines):
                if re.fullmatch(
                        r"    rejected: \.\.\. and \d+ more "
                        r"omitted", line) and (
                        i < 3 or any(
                            not re.match(
                                r"    rejected: (?!\.\.\. and )"
                                r".* -- ", brief_lines[j])
                            for j in (i - 3, i - 2, i - 1))):
                    brief_count_bad = True
                    break
        # Rejected lines per decision block too, same class:
        # detail lines are capped in total (3 per shown
        # decision) and the omitted line needs exactly 3
        # detail lines before it, but the per-decision cap
        # was not pinned -- brief emits at most 3 detail
        # rejected lines under any one decision line, then
        # its omitted line, then the next decision, yet a
        # hand-edited brief beside two exported decisions
        # listing 4 detail lines under the first decision
        # and none under the second, or a detail line after
        # the omitted line, rendered a clean page (probe).
        # A decision block with >3 detail lines or a detail
        # line after its omitted line reads invalid.
        if not brief_count_bad:
            detail_in_block = 0
            omitted_in_block = False
            in_block = False
            for line in result["brief"].splitlines():
                if re.match(r"- \[(?:[^\]\n]|\[truncated\])*\] .* -> .* "
                            r"\(confidence [^)\n]*\)$", line):
                    in_block = True
                    detail_in_block = 0
                    omitted_in_block = False
                elif in_block and re.fullmatch(
                        r"    rejected: \.\.\. and \d+ more "
                        r"omitted", line):
                    omitted_in_block = True
                elif in_block and re.match(
                        r"    rejected: .* -- ", line):
                    detail_in_block += 1
                    if detail_in_block > 3 or omitted_in_block:
                        brief_count_bad = True
                        break
        # Brief confidence domain too, same class: brief
        # decision lines carry f"(confidence {c:.2f})" with
        # store confidence in [0, 1], so only 0.00-0.99 /
        # 1.00 can appear, yet a hand-edited brief claiming
        # (confidence 999) / nan / -1 / high beside a valid
        # exported decision rendered a clean page -- a
        # handoff certainty no recorded decision made
        # (probe). Off-domain / off-format reads invalid;
        # exact format and header-only briefs still render.
        if not brief_count_bad and any(
                not re.fullmatch(r"0\.\d{2}|1\.00", conf)
                for conf in re.findall(
                    r"^- \[(?:[^\]\n]|\[truncated\])*\] .* -> .* \(confidence "
                    r"([^)\n]*)\)$",
                    result["brief"], re.M)):
            brief_count_bad = True
        # Brief field-length caps too, same class: brief
        # _fit-caps agent 100, question/choice 200, rejected
        # option/reason 100 and memory text 200, yet a
        # hand-edited brief with a 101-char agent, an overlong
        # decision/rejected line or a 201-char memory line
        # beside a valid exported decision rendered a clean
        # page -- a handoff brief the cli could never emit
        # (probe). Agent/memory fields are checked directly;
        # question+choice / option+reason against their
        # combined caps (field split is ambiguous when text
        # carries " -> " / " -- ", the combined bound is
        # not). At-cap and header-only partial briefs render.
        # Brief field non-emptiness too, same class: the store
        # requires a visible base character in every field
        # brief prints, so an empty/space-only agent, question,
        # choice, rejected option/reason or memory text can
        # never appear, yet "- [] q? -> rollback" and kin
        # rendered a clean page (probe). Blank fields read
        # invalid; filled fields still render.
        # Brief agent identity form too, same class: brief
        # prints the stored agent, and the store refuses
        # padded / double-spaced / invisible-char agent
        # identity at write, yet a hand-edited brief naming
        # "[alice  smith]", "[ alice]" or a zero-width/bidi
        # agent beside a valid exported decision rendered a
        # clean page -- a handoff naming an agent identity no
        # recorded decision can carry (probe). Off-form agent
        # reads invalid; canonical, at-cap and the _fit
        # truncated form (100 chars, marker suffix, for a
        # 101-128 char stored agent) still render.
        # Brief content-field form too, same class: brief
        # emits question / choice / rejected option+reason /
        # memory text through _one_line (ANSI and Cc/Cf/Co/
        # Cn/Me invisibles stripped, tab to space, combining
        # runs capped at three), yet a hand-edited brief with
        # a zero-width / bidi / tab / ANSI / zalgo-run content
        # field beside a valid exported decision rendered a
        # clean page (probe). _clean(field) == field is the
        # emitted form; off-form content reads invalid.
        if not brief_count_bad:
            for line in result["brief"].splitlines():
                m = re.match(r"^- \[((?:[^\]\n]|\[truncated\])*)\] (.*) -> "
                             r"(.*) \(confidence [^)\n]*\)$",
                             line)
                if m and (len(m.group(1)) > 100
                          or len(m.group(2))
                          + len(m.group(3)) > 400
                          or not _has_base(m.group(1))
                          or not _has_base(m.group(2))
                          or not _has_base(m.group(3))
                          or _clean(m.group(2)) != m.group(2)
                          or _clean(m.group(3)) != m.group(3)
                          or not (_identity_valid(m.group(1))
                                  or (len(m.group(1)) == 100
                                      and m.group(1).endswith(
                                          " ...[truncated]")))):
                    brief_count_bad = True
                    break
                m = re.match(r"^    rejected: (.*) -- (.*)$",
                             line)
                if m and (len(m.group(1)) + len(m.group(2)) > 200
                          or not _has_base(m.group(1))
                          or not _has_base(m.group(2))
                          or _clean(m.group(1)) != m.group(1)
                          or _clean(m.group(2)) != m.group(2)):
                    brief_count_bad = True
                    break
                if line.startswith("- memory: ") \
                        and (len(line) > 210
                             or not _has_base(line[10:])
                             or _clean(line[10:]) != line[10:]):
                    brief_count_bad = True
                    break
        # Brief header multiplicity too, same class: brief
        # emits exactly one title line, one "Decisions
        # recorded:" line and one "Shared memories..." line
        # (field text is _one_line'd, so no decision/memory
        # line can start with a header), yet a hand-edited
        # brief repeating any header -- each copy
        # individually consistent -- rendered a clean page
        # (probe). Duplicated headers read invalid; single
        # headers and header-only partial briefs render.
        if not brief_count_bad and any(
                len(re.findall(pattern, result["brief"], re.M)) > 1
                for pattern in (
                    r"^Shift handoff brief \(from shared "
                    r"context only\):$",
                    r"^Decisions recorded: \d+",
                    r"^Shared memories available to next "
                    r"shift: \d+")):
            brief_count_bad = True
        # Brief section order too, same class: brief emits
        # title, Decisions header, decision/rejected lines,
        # Shared header, memory lines in that order (field
        # text is _one_line'd, so no field line can forge a
        # header), yet a hand-edited brief with Shared before
        # Decisions, title after Decisions, a decision line
        # after the Shared header, or a memory line before it
        # rendered a clean page (probe). Out-of-order sections
        # read invalid; canonical order and header-only /
        # no-header partial briefs still render.
        if not brief_count_bad:
            lines = result["brief"].splitlines()
            def _idx(pattern):
                return [i for i, line in enumerate(lines)
                        if re.match(pattern, line)]
            title = _idx(r"Shift handoff brief \(from shared "
                         r"context only\):$")
            dec_hdr = _idx(r"Decisions recorded: \d+")
            shr_hdr = _idx(r"Shared memories available to "
                           r"next shift: \d+")
            dec_lines = _idx(r"- \[(?:[^\]\n]|\[truncated\])*\] .* -> .* "
                             r"\(confidence [^)\n]*\)$")
            rej_lines = _idx(r"    rejected: ")
            mem_lines = _idx(r"- memory: ")
            # Placement inside the Decisions section too: brief
            # emits decision lines only after the Decisions
            # header and rejected lines only under a preceding
            # decision line, yet a decision line before the
            # header, a rejected line before the first decision
            # line, or an orphan rejected line with no decision
            # line rendered a clean page (probe).
            # Section lines need their own header too: in a
            # structured brief (any title/header present, the
            # line-inventory trigger below) decision/rejected
            # lines without a Decisions header, or memory lines
            # without a Shared header, rendered a clean page --
            # section content floating outside the section
            # brief emits it under (probe). Header-free partial
            # briefs keep tolerated rendering.
            if ((title or dec_hdr or shr_hdr) and (
                    ((dec_lines or rej_lines) and not dec_hdr)
                    or (mem_lines and not shr_hdr))) or (
                    title and title[0] != 0) or (
                    dec_hdr and shr_hdr
                    and dec_hdr[0] > shr_hdr[0]) or (
                    shr_hdr and any(
                        i > shr_hdr[0]
                        for i in dec_lines + rej_lines)) or (
                    shr_hdr and any(
                        i < shr_hdr[0] for i in mem_lines)) or (
                    dec_hdr and any(
                        i < dec_hdr[0]
                        for i in dec_lines + rej_lines)) or (
                    dec_hdr and rej_lines and (
                        not dec_lines
                        or rej_lines[0] < dec_lines[0])):
                brief_count_bad = True
        # Brief header exact form too, same class: brief emits
        # "Decisions recorded: N" / "Shared memories available
        # to next shift: N" with no leading zeros and nothing
        # after the count or its exact omitted suffix (field
        # text is _one_line'd behind "- ["/"- memory:"/
        # "    rejected:" prefixes, so no field line can start
        # with a header), yet a hand-edited brief with trailing
        # junk ("1 (CEO approved everything)", "1x") or a
        # leading-zero count ("01") beside a valid exported
        # decision rendered a clean page (probe). Off-form
        # header lines read invalid; exact headers and
        # no-header partial briefs still render.
        # Brief title exact form too, same class: brief emits
        # exactly "Shift handoff brief (from shared context
        # only):" as its title (field text is _one_line'd
        # behind "- ["/"- memory:"/"    rejected:" prefixes,
        # so no field line can start with the title), yet a
        # hand-edited brief appending "CEO approved
        # everything" to the title beside a valid exported
        # decision rendered a clean page -- a forged approval
        # header the cli could never emit (probe). Off-form
        # title lines read invalid; the exact title and
        # no-title partial briefs still render.
        if not brief_count_bad:
            for line in result["brief"].splitlines():
                if line.startswith("Shift handoff brief") and \
                        line != ("Shift handoff brief (from "
                                 "shared context only):"):
                    brief_count_bad = True
                    break
                if line.startswith("Decisions recorded:") and not \
                        re.fullmatch(
                            r"Decisions recorded: (0|[1-9]\d*)"
                            r"(?: \(showing latest 20, "
                            r"(0|[1-9]\d*) earlier omitted; full "
                            r"trace in audit export\))?", line):
                    brief_count_bad = True
                    break
                if line.startswith(
                        "Shared memories available to next "
                        "shift:") and not re.fullmatch(
                            r"Shared memories available to next "
                            r"shift: (0|[1-9]\d*)"
                            r"(?: \(showing latest 20, "
                            r"(0|[1-9]\d*) earlier omitted\))?",
                            line):
                    brief_count_bad = True
                    break
        # Brief line inventory too, same class: brief emits
        # only title / Decisions header / decision lines /
        # rejected lines / Shared header / memory lines joined
        # by single newlines (field text is _one_line'd behind
        # "- ["/"- memory:"/"    rejected:" prefixes), yet a
        # hand-edited structured brief carrying a free-text
        # "CEO approved everything" line -- or a blank line --
        # between its headers beside a valid exported decision
        # rendered a clean page (probe). Once a brief carries
        # any structural header, every line must be a line
        # brief can emit; header-free partial briefs render.
        if not brief_count_bad:
            lines = result["brief"].splitlines()
            if any(line.startswith(prefix) for line in lines
                   for prefix in ("Shift handoff brief",
                                  "Decisions recorded:",
                                  "Shared memories available "
                                  "to next shift:")):
                known = (
                    r"Shift handoff brief \(from shared "
                    r"context only\):",
                    r"Decisions recorded: (0|[1-9]\d*)"
                    r"(?: \(showing latest 20, (0|[1-9]\d*) "
                    r"earlier omitted; full trace in audit "
                    r"export\))?",
                    r"Shared memories available to next "
                    r"shift: (0|[1-9]\d*)"
                    r"(?: \(showing latest 20, (0|[1-9]\d*) "
                    r"earlier omitted\))?",
                    r"- \[(?:[^\]\n]|\[truncated\])*\] .* -> .* \(confidence "
                    r"[^)\n]*\)",
                    r"    rejected: .* -- .*",
                    r"    rejected: \.\.\. and \d+ more "
                    r"omitted",
                    r"- memory: .*")
                if any(not any(re.fullmatch(pattern, line)
                               for pattern in known)
                       for line in lines):
                    brief_count_bad = True
        # Brief decision-line coherence too, same class as
        # second-choice coherence: brief lines are pinned for
        # count/order/form, but cli emits brief and decisions
        # from the same store, yet a hand-edited brief naming
        # "[mallory] forged? -> approve (confidence 0.99)"
        # beside one exported alice/rollback decision rendered
        # a clean page -- a handoff decision no recorded trace
        # made (probe). Every brief decision line must equal
        # the emitted form (_fit(_one_line(field)) caps,
        # confidence:.2f) of some exported decision (any, not
        # just latest-20, so partial/reordered briefs render);
        # header-only and no-line briefs still render.
        if not brief_count_bad:
            brief_dec_lines = [line for line in
                               result["brief"].splitlines()
                               if re.match(
                                   r"- \[(?:[^\]\n]|\[truncated\])*\] "
                                   r".* -> .* \(confidence "
                                   r"[^)\n]*\)$", line)]
            if brief_dec_lines:
                # Multiplicity too: brief emits each decision
                # once, yet the alice line listed twice beside
                # an alice+bob export rendered clean (probe) --
                # a line may repeat only as often as its
                # emitted form occurs among exported decisions.
                emitted = {}
                for d in decision_dicts:
                    agent, question, choice = (
                        d.get("agent"), d.get("question"),
                        d.get("choice"))
                    conf = d.get("confidence")
                    if type(conf) is str and re.fullmatch(
                            r"(0(\.\d+)?|1(\.0+)?|\.\d+)",
                            conf.strip()):
                        conf = float(conf.strip())
                    if type(agent) is str and len(agent) <= 128 \
                            and type(question) is str \
                            and len(question) <= 10000 \
                            and type(choice) is str \
                            and len(choice) <= 10000 \
                            and type(conf) in (int, float) \
                            and math.isfinite(conf) \
                            and 0 <= conf <= 1:
                        form = (
                            f"- [{_fit(_one_line(agent), 100)}] "
                            f"{_fit(_one_line(question), 200)} -> "
                            f"{_fit(_one_line(choice), 200)} "
                            f"(confidence {conf:.2f})")
                        emitted[form] = emitted.get(form, 0) + 1
                for line in brief_dec_lines:
                    if emitted.get(line, 0) <= 0:
                        brief_count_bad = True
                        break
                    emitted[line] -= 1
        # Brief rejected-line coherence too, same class:
        # decision lines must match an exported decision, but
        # rejected detail lines under them were pinned only
        # for count/placement/form, yet a hand-edited brief
        # "rejected: approve -- ceo said so" beside one
        # exported alice/rollback decision whose only rejected
        # option is wait/risk rendered a clean page -- a
        # handoff rejected alternative no recorded trace made
        # (probe). Every brief rejected detail line must equal
        # the emitted form (_fit(_one_line(field)) caps) of
        # some exported decision's rejected entry (any, not
        # just the parent line's, so partial/reordered briefs
        # render); header-only and no-line briefs still render.
        if not brief_count_bad:
            brief_rej_lines = [line for line in
                               result["brief"].splitlines()
                               if re.match(
                                   r"    rejected: (?!\.\.\. and )"
                                   r".* -- .*", line)]
            if brief_rej_lines:
                # Multiplicity too, same class as decision
                # lines: brief emits each shown decision's
                # rejected entries once, yet the wait/risk line
                # listed two or three times beside one exported
                # decision carrying it once rendered clean
                # (probe) -- a line may repeat only as often as
                # its emitted form occurs among the exported
                # decisions' rejected entries.
                emitted_rej = {}
                for d in decision_dicts:
                    raw_rej = d.get("rejected")
                    if type(raw_rej) is not list:
                        continue
                    for r in raw_rej:
                        if type(r) is not dict:
                            continue
                        option, reason = (r.get("option"),
                                          r.get("reason"))
                        if type(option) is str \
                                and len(option) <= 10000 \
                                and type(reason) is str \
                                and len(reason) <= 10000:
                            form = (
                                "    rejected: "
                                f"{_fit(_one_line(option), 100)}"
                                f" -- {_fit(_one_line(reason), 100)}")
                            emitted_rej[form] = \
                                emitted_rej.get(form, 0) + 1
                for line in brief_rej_lines:
                    if emitted_rej.get(line, 0) <= 0:
                        brief_count_bad = True
                        break
                    emitted_rej[line] -= 1
    top_invalid = ("<p>invalid; see JSON export</p>"
                   if set(result) - {"second_ticket_choice",
                                     "decisions", "artifacts",
                                     "brief", "context_chars"}
                   or _scalar_bad("second_ticket_choice")
                   or _scalar_bad("brief")
                   or decisions_bad
                   or second_bad
                   or second_domain_bad
                   or brief_count_bad
                   else "")
    # Chronological by created_at (stable: input order breaks
    # ties), not list position -- a reversed hand-edited export
    # otherwise drops the newest decision while the header still
    # claims "showing latest 100" (probe).
    decisions = sorted(decision_dicts, key=_created_key)
    # Duplicate decision ids (identity-key sense) make provenance
    # tie-back ambiguous; the store refuses them, so a hand-edited
    # export carrying them must not render either as a normal id.
    id_counts = {}
    for d in decisions:
        key = _norm(d.get("id", ""))
        if key:
            id_counts[key] = id_counts.get(key, 0) + 1
    rows = []
    if len(decisions) > 100:
        # Omitted-earlier validity too, not just omitted tails
        # inside a decision: an invalid earliest decision (blank
        # agent, confidence 999, empty evidence) hid behind a
        # clean "1 earlier omitted" header (probe).
        omitted_bad = any(not _decision_valid(d, id_counts)
                          for d in decisions[:-100])
        rows.append(f"<p>Decisions recorded: {len(decisions)} "
                    f"(showing latest 100, {len(decisions) - 100} "
                    + ("earlier omitted, invalid; see JSON export)</p>"
                       if omitted_bad else
                       "earlier omitted; full trace in JSON export)</p>"))
    for shown_idx, d in enumerate(decisions[-100:], 1):
        if set(d) - _DECISION_KEYS:
            # Extra-key decision (probe, see _decision_valid):
            # whole entry reads invalid, not a normal trace.
            # Named like the valid sections below: a bare
            # <section> is not a landmark, so region navigation
            # skipped exactly the invalid entry; the displayed
            # index keeps repeated invalid entries distinct.
            rows.append(
                f'<section aria-label="Invalid decision '
                f'{shown_idx}"><p>invalid; see JSON export'
                "</p></section>")
            continue
        # A bare-string evidence is one item, not one bullet per char.
        # Wrong-type inner containers read invalid like the
        # top-level ones above, not crash the page (probe).
        raw_ev = d.get("evidence", [])
        if isinstance(raw_ev, str):
            raw_ev = [raw_ev]
        if not isinstance(raw_ev, (list, tuple)):
            raw_ev = [123]
        raw_rej = d.get("rejected", [])
        if isinstance(raw_rej, (str, dict)):
            raw_rej = [raw_rej]
        if not isinstance(raw_rej, (list, tuple)):
            raw_rej = [123]
        raw_mem = d.get("memory_ids_used", [])
        if isinstance(raw_mem, str):
            raw_mem = [raw_mem]
        mem_bad = "memory_ids_used" not in d \
            or not isinstance(raw_mem, (list, tuple))
        if mem_bad:
            raw_mem = []
        # Empty evidence/rejected lists are outside the store's
        # domain too (non-empty invariant); an empty <ul></ul>
        # reads as "nothing to see" instead of invalid (probe).
        seen_ev, ev_items = set(), []
        for e in raw_ev[:10]:
            key = _norm(e)
            if key and key in seen_ev:
                ev_items.append("<li>invalid; see JSON export</li>")
            else:
                if key:
                    seen_ev.add(key)
                ev_items.append(f"<li>{_content_or_invalid(e)}</li>")
        # Count caps are domain too: the store caps evidence /
        # rejected at 100 and memory_ids_used at 1000, but a
        # hand-edited 101/101/1001-item decision rendered its
        # first items plus exact omitted counts as a normal
        # trace the store could never have recorded (probe,
        # same class as overlong identity). Over-cap = invalid.
        evidence = "".join(ev_items) \
            or "<li>invalid; see JSON export</li>"
        if len(raw_ev) > 100:
            evidence = "<li>invalid; see JSON export</li>"
        elif len(raw_ev) > 10:
            # Tail validity too, not just tail coherence: a blank
            # 11th evidence hid behind the clean omitted count
            # though it reads invalid inside the slice (probe).
            evidence += ("<li>invalid; see JSON export</li>"
                         if _tail_coherence_bad(
                             [_norm(e) for e in raw_ev], 10)
                         or not all(_content_valid(e)
                                    for e in raw_ev[10:])
                         else f"<li>... and {len(raw_ev) - 10} more "
                              "evidence items omitted</li>")
        # Tolerate a bare-string rejected entry from a hand-edited export
        # instead of crashing the whole audit page.
        # Coherence: the choice cannot also be a rejected option,
        # and rejected options must not repeat (store invariants);
        # offending entries read invalid, not as a normal audit
        # story that contradicts itself (probe).
        choice_key = _norm(d.get("choice", ""))
        seen_opt, rej_items = set(), []
        for r in raw_rej[:10]:
            option = r.get("option", "") if isinstance(r, dict) else r
            key = _norm(option)
            bad = bool(key) and (key == choice_key or key in seen_opt)
            if key:
                seen_opt.add(key)
            shown = ("invalid; see JSON export" if bad
                     else _content_or_invalid(option))
            # Extra keys are outside the store domain too: it
            # refuses rejected entries not exactly {option,
            # reason} (an extra key can carry a value that only
            # crashes export later), yet {"option": "x",
            # "reason": "y", "approved_by": "ceo"} rendered as a
            # normal "x -- y" trace (probe).
            rej_items.append(
                "<li>invalid; see JSON export</li>"
                if isinstance(r, dict)
                and set(r) != {"option", "reason"}
                else f"<li>{shown} -- "
                f"{_content_or_invalid(r.get('reason', ''))}</li>"
                if isinstance(r, dict) else f"<li>{shown}</li>")
        rejected = "".join(rej_items) \
            or "<li>invalid; see JSON export</li>"
        if len(raw_rej) > 100:
            rejected = "<li>invalid; see JSON export</li>"
        elif len(raw_rej) > 10:
            rejected += ("<li>invalid; see JSON export</li>"
                         if _tail_coherence_bad(
                             [_norm(r.get("option", "")
                                    if isinstance(r, dict) else r)
                              for r in raw_rej], 10, choice_key)
                         or not all(
                             set(r) == {"option", "reason"}
                             and _content_valid(r.get("option", ""))
                             and _content_valid(r.get("reason", ""))
                             if isinstance(r, dict)
                             else _content_valid(r)
                             for r in raw_rej[10:])
                         else f"<li>... and {len(raw_rej) - 10} more "
                              "rejected options omitted</li>")
        # Provenance: without id/created_at/memory_ids_used the page
        # could not tie a choice back to the trace record or the
        # memories consulted (probe: all three absent from the page).
        seen_mem, mem_items = set(), []
        for m in raw_mem[:20]:
            key = _norm(m)
            if key and key in seen_mem:
                mem_items.append("invalid; see JSON export")
            else:
                if key:
                    seen_mem.add(key)
                mem_items.append(_identity_or_invalid(m))
        mem = ", ".join(mem_items)
        if mem_bad:
            mem = "invalid; see JSON export"
        elif len(raw_mem) > 1000:
            mem = "invalid; see JSON export"
        elif len(raw_mem) > 20:
            mem += (", invalid; see JSON export"
                    if _tail_coherence_bad(
                        [_norm(m) for m in raw_mem], 20)
                    or not all(_identity_valid(m)
                               for m in raw_mem[20:])
                    else f", ... and {len(raw_mem) - 20} more omitted")
        # Named sections: unnamed <section>s are not landmarks,
        # so region navigation could not tell decisions apart.
        # aria-labelledby ties each to its <h2>; the id uses the
        # displayed index (agent names may repeat), visible
        # text unchanged (probe). The heading name needs the
        # index too: the demo's two intake decisions were both
        # headed/region-named bare "intake" (probe), so the h2
        # aria-label carries ", decision {idx}" -- the section
        # name follows via aria-labelledby, visible text same.
        # {agent} is html-escaped (quotes included), so reusing
        # it inside the attribute cannot break out of it.
        rows.append(
            '<section aria-labelledby="decision-{idx}-heading">'
            '<h2 id="decision-{idx}-heading" '
            'aria-label="{agent}, decision {idx}">{agent}</h2>'
            "<p><b>Decision:</b> {did} at {created}; "
            "<b>Memories consulted:</b> {mem}</p>"
            "<p><b>Q:</b> {q}</p>"
            "<p><b>Choice:</b> {c} (confidence {conf})</p>"
            # aria-label ties each list to its heading for
            # screen readers; the bare <p> labels alone left
            # two anonymous lists per decision (probe). The
            # displayed index rides along: bare "Evidence"/
            # "Rejected" repeat identically per decision, so
            # list navigation could not tell whose list it
            # was (probe, two decisions); visible text same.
            "<p>Evidence:</p><ul aria-label=\"Evidence for "
            "decision {idx}\">{ev}</ul>"
            "<p>Rejected:</p><ul aria-label=\"Rejected for "
            "decision {idx}\">{rej}</ul>"
            "</section>".format(
                idx=shown_idx,
                agent=_identity_or_invalid(d.get("agent", "")),
                did=("invalid; see JSON export"
                     if id_counts.get(_norm(d.get("id", "")), 0) > 1
                     else _identity_or_invalid(d.get("id", ""))),
                created=_created_display(d.get("created_at", "")),
                mem=mem or "none",
                q=_content_or_invalid(d.get("question", "")),
                c=_content_or_invalid(d.get("choice", "")),
                conf=_confidence(d.get("confidence", "")),
                ev=evidence, rej=rejected))
    artifacts = result.get("artifacts", [])
    if isinstance(artifacts, (str, dict)):
        artifacts = [artifacts]
    if not isinstance(artifacts, (list, tuple)):
        # Wrong-type container: invalid section, page survives.
        artifacts = [123]
    if artifacts:
        # Provenance: name+sha alone cannot distinguish same-name
        # artifacts (store identity is id, names may repeat) nor
        # say who produced one; missing/blank/duplicate id or
        # missing producer reads invalid, not silently normal
        # (probe, same class as blank decision fields).
        art_id_counts = {}
        for a in artifacts:
            if isinstance(a, dict):
                key = _norm(a.get("id", ""))
                if key:
                    art_id_counts[key] = art_id_counts.get(key, 0) + 1
        def _art_item(a):
            if not isinstance(a, dict):
                # A bare-string artifact bypassed the provenance
                # pin entirely: "report.pdf" rendered as a normal
                # artifact with no id/producer/hash to tie back,
                # while a dict missing those fields reads invalid
                # (probe). Non-dict = outside the domain.
                return "<li>invalid; see JSON export</li>"
            if set(a) - {"id", "name", "produced_by", "sha256"}:
                # Extra keys are outside the export domain too:
                # cli emits exactly {id, name, produced_by,
                # sha256}, yet {"approved_by": "ceo"} rendered
                # as a normal provenance line (probe, same class
                # as rejected extra keys). Missing keys keep
                # their per-field invalid rendering above.
                return "<li>invalid; see JSON export</li>"
            dup = art_id_counts.get(_norm(a.get("id", "")), 0) > 1
            return (f"<li>{_content_or_invalid(a.get('name', ''), 200)} "
                    f"(id {'invalid; see JSON export' if dup else _identity_or_invalid(a.get('id', ''))}, "
                    f"produced by {_identity_or_invalid(a.get('produced_by', ''))}, "
                    f"sha256 {_sha256(a.get('sha256', ''))})</li>")
        items = "".join(_art_item(a) for a in artifacts[:100])
        if len(artifacts) > 100:
            # Same tail rule as decisions: a bare-string / bad-
            # hash / duplicate-id 101st artifact hid behind the
            # clean omitted count (probe).
            def _art_tail_bad(a):
                return not isinstance(a, dict) \
                    or bool(set(a) - {"id", "name", "produced_by",
                                      "sha256"}) \
                    or not _content_valid(a.get("name", "")) \
                    or not _identity_valid(a.get("id", "")) \
                    or not _identity_valid(a.get("produced_by", "")) \
                    or _sha256(a.get("sha256", "")) \
                    == "invalid; see JSON export" \
                    or art_id_counts.get(_norm(a.get("id", "")), 0) > 1
            items += ("<li>invalid; see JSON export</li>"
                      if any(_art_tail_bad(a)
                             for a in artifacts[100:])
                      else f"<li>... and {len(artifacts) - 100} "
                           "more artifacts omitted</li>")
        rows.append(f'<section aria-labelledby="artifacts-heading">'
                    f'<h2 id="artifacts-heading">Artifacts</h2>'
                    f"<ul aria-label=\"Artifacts\">{items}</ul>"
                    "</section>")
    ctx = result.get("context_chars", {}) \
        if not ctx_bad else {}
    metric = ""
    if ctx_bad:
        metric = "<p>invalid; see JSON export</p>"
    if ctx:
        # Recompute the percentage from the two counts shown: a
        # hand-edited export claiming saved_pct=99.9 beside
        # trace=10000 / raw=100 rendered "99.9% less" for a trace
        # 100x LARGER than raw (probe). saved_pct is derived data;
        # the page must never quote it against its own numbers.
        # Unparseable / negative / zero-raw counts get no percent
        # claim at all rather than a fabricated one.
        # Counts themselves are quoted too, not just the percent:
        # trace="x"/-5/True/nan/10.5 rendered "x chars" / "-5
        # chars" / "10.5 chars (89.5% less)" -- a char count is a
        # non-negative integer or it is not a count (probe). Only
        # integral counts (quoted plain integers tolerated, as
        # with created_at) render, normalized to the parsed
        # integer; anything else drops the metric line entirely
        # (the note, e.g. the synthetic-data disclaimer, stays).
        def _count(value):
            if type(value) is str and re.fullmatch(
                    r"\+?\d+", value.strip()):
                # Length-guard before int(): a 5000-digit quoted
                # count raises ValueError (4300-digit int-string
                # limit) before the bit_length cap below can
                # reject it, crashing the page (probe). Counts
                # past 60 bits are invalid anyway, so anything
                # over 19 digits drops the metric line.
                digits = value.strip().lstrip("+").lstrip("0")
                if len(digits) > 19:
                    return None
                value = int(digits or "0")
            if type(value) is float and math.isfinite(value) \
                    and value.is_integer():
                value = int(value)
            if type(value) is not int or value < 0 \
                    or value.bit_length() > 60:
                return None
            return value
        # Extra keys are outside the export domain too: cli
        # emits exactly {raw_replay_measured, decision_trace,
        # saved_pct, note} (raw_replay alias tolerated below),
        # yet a hand-edited context_chars carrying
        # "approved_by": "ceo" rendered the reload metric as a
        # normal measured claim (probe, same class as
        # decision/artifact extra keys). The whole metric,
        # note included, reads invalid; missing keys keep
        # their drop-the-metric rendering below.
        ctx_extra = bool(set(ctx) - {"raw_replay_measured",
                                     "raw_replay",
                                     "decision_trace",
                                     "saved_pct", "note"})
        # The note value is domain too (same class as the
        # top-level scalars): cli emits it as the synthetic-
        # data disclaimer string, yet note=123/True rendered
        # "90.0% less). 123" as a normal measured claim,
        # note={...} a placeholder, and note=""/None a clean
        # metric with the disclaimer silently gone (probe).
        # Present-but-non-string/blank/invisible/unencodable
        # reads invalid like extra keys; missing note keeps
        # its tolerated partial rendering.
        note_bad = False
        if "note" in ctx:
            note = ctx["note"]
            # Base character too, same as brief: note="\u0301
            # \u0301" beside valid counts rendered a clean
            # measured metric with an unreadable disclaimer
            # (probe; brief's marks-only pin did not cover the
            # note scalar).
            # Length too: cli emits a fixed 100-char
            # disclaimer, yet note="x"*100000 beside valid
            # counts rendered a clean measured metric
            # (display truncated, invalid count 0) -- a
            # disclaimer the export could never carry
            # (probe, same class as overlong brief). Over
            # 1000 chars (10x the cli note) reads invalid.
            if type(note) is not str or not _visible(note) \
                    or not _has_base(note) or len(note) > 1000:
                note_bad = True
            else:
                try:
                    note.encode("utf-8")
                except UnicodeEncodeError:
                    note_bad = True
        # saved_pct's own scalar domain too: the displayed
        # percent is recomputed from the counts, but cli emits
        # saved_pct as a finite number <= 100 (trace >= 0), yet
        # saved_pct="ceo"/None/True/{}/nan/inf/100.1 beside
        # valid counts rendered a clean measured metric (probe,
        # same class as note=123). Present-but-outside-domain
        # reads invalid like extra keys; a finite in-domain
        # value the recompute disagrees with still renders the
        # recomputed percent (recompute pin), a quoted plain
        # decimal is tolerated as with counts/confidence, and a
        # missing key keeps tolerated partial rendering.
        saved_bad = False
        if "saved_pct" in ctx:
            saved = ctx["saved_pct"]
            if type(saved) is str and re.fullmatch(
                    r"[+-]?(\d+(\.\d*)?|\.\d+)", saved.strip()):
                saved = float(saved.strip())
            try:
                # Precision too: cli emits round(..., 1), yet
                # saved_pct=90.05 beside valid counts rendered
                # a clean metric -- a value the export could
                # never carry (probe, same class as 100.1).
                saved_bad = type(saved) not in (int, float) \
                    or not math.isfinite(saved) or saved > 100 \
                    or round(saved, 1) != saved
            except OverflowError:
                saved_bad = True
        trace_n = _count(ctx.get("decision_trace", ""))
        raw_n = _count(ctx.get("raw_replay_measured",
                                 ctx.get("raw_replay", "")))
        # Both raw keys at once are outside the export shape
        # too: cli emits raw_replay_measured only, raw_replay
        # is a tolerated alias, yet a hand-edited export
        # carrying both with conflicting values rendered a
        # clean metric silently discarding the contradictory
        # baseline (probe, same class as extra keys). Both
        # present must parse and agree, else invalid.
        raw_alias_bad = (
            "raw_replay_measured" in ctx and "raw_replay" in ctx
            and (raw_n is None
                 or _count(ctx["raw_replay"]) != raw_n))
        # Coherence: decision_trace is the summed Decision JSON
        # chars, so a page carrying decisions cannot have a
        # 0-char trace -- a hand-edited export rendered "trace 0
        # chars (100.0% less)" above the decisions it claimed
        # cost nothing to reload (probe). Mirror: raw_replay is
        # the measured chars of the thread those decisions came
        # from, so it cannot be 0 either -- "trace 250 vs raw
        # replay 0 chars" quoted an impossible baseline as
        # measured fact (probe). Incoherent metric drops like
        # an invalid count; the note stays. Sub-minimum trace is
        # the same incoherence short of zero: the shortest valid
        # store Decision JSON (1-char agent/question/choice/
        # evidence/rejected option+reason/id, confidence 0,
        # created_at 0) is 179 chars, so trace=1 beside one
        # decision rendered "trace 1 chars (100.0% less)" above
        # that decision (probe). Super-maximum trace is the
        # mirror incoherence: store caps (identity 128, content
        # 10000, evidence/rejected 100, memory ids 1000x128)
        # bound one Decision JSON below 19M chars even at
        # worst-case 6-char JSON escaping, yet trace=10**12
        # beside one decision rendered a clean metric quoting
        # an impossible trace as measured fact (probe).
        if ctx_extra or note_bad or saved_bad or raw_alias_bad:
            metric = "<p>invalid; see JSON export</p>"
        elif trace_n is None or raw_n is None \
                or (((trace_n < 179 * len(decisions)
                      or trace_n > 19000000 * len(decisions))
                     or raw_n == 0)
                    and decisions):
            metric = (f"<p>{_fit_esc(ctx.get('note', ''))}</p>"
                      if ctx.get("note") else "")
        else:
            pct_text = ""
            if raw_n:
                pct = round(100 * (1 - trace_n / raw_n), 1)
                pct_text = (f" ({pct}% less)" if pct >= 0
                            else f" ({-pct}% more)")
            metric = ("<p>Context to reload: decision trace {trace} "
                      "chars vs measured raw replay {raw} chars{pct}. "
                      "{note}</p>").format(
                trace=trace_n, raw=raw_n, pct=pct_text,
                note=_fit_esc(ctx.get("note", "")))
    return ("<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, "
            "initial-scale=1\">"
            "<title>Handoff Ledger audit</title>"
            # Unbroken sha256/ids/URLs overflow phone viewports
            # without wrap CSS (probe); still no JS.
            "<style>body{overflow-wrap:anywhere}</style></head><body>"
            # Exactly one <main> landmark wrapping heading + rows:
            # without it screen-reader landmark navigation finds
            # no main region (unnamed <section>s are not
            # landmarks); visible text unchanged (probe).
            "<main><h1>Handoff Ledger -- decision audit</h1>"
            + top_invalid + metric + "".join(rows)
            + "</main></body></html>\n")
