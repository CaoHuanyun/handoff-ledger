"""Three deterministic agents sharing one context store.

Deterministic on purpose for the skeleton: the demo must run offline,
cost $0, and produce identical traces on every take of the video.
An LLM can replace each agent's `run` body later; the contract --
read shared context first, record a Decision with evidence and
rejected options, write back what was learned -- stays the same.
"""
from __future__ import annotations

import re
import unicodedata

from .memory_store import MemoryStore, _fold_diacritics
from .models import Artifact, Decision, MemoryItem

# Tiny runbook knowledge seeded into the datapack (knowledge primitive).
RUNBOOK = [
    ("Checkout 5xx runbook",
     "If checkout returns 5xx after a deploy, check the payment gateway "
     "timeout setting first; a 2s timeout under load causes cascading "
     "retries. Rollback is safe but loses the pricing fix."),
    ("Escalation policy",
     "Customer-facing outages over 30 minutes need a status-page post "
     "approved by the on-call lead."),
]


def _unique_evidence(items: list[str]) -> list[str]:
    # The store refuses duplicate evidence (audit coherence); agents
    # must dedupe what they generate -- e.g. two identical shared
    # memories after a repeated investigator run -- instead of
    # crashing the story on a legitimate repeat.
    seen, out = set(), []
    for item in items:
        # Same norm as the store: spacing/invisible variants of one
        # evidence line must dedupe here, not crash record_decision.
        item = re.sub(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|"
                      r"\][^\x07\x1b]*(?:\x07|\x1b\\))", "", item)
        # NFKC, matching the store's _norm_text: fullwidth and ASCII
        # spellings of one evidence line deduped differently here
        # (NFC) than at record_decision (NFKC), so two such shared
        # memories crashed intake on duplicate evidence (probe).
        # Diacritic fold too, matching _norm_text: accented +
        # unaccented copies of one evidence line must dedupe here,
        # not crash record_decision as duplicate evidence.
        key = " ".join(_fold_diacritics("".join(
            c for c in unicodedata.normalize("NFKC", item)
            if unicodedata.category(c) not in ("Cc", "Cf", "Co", "Cn", "Me")
            and c not in "\u115f\u1160\u17b4\u17b5\u034f"
                          "\u180b\u180c\u180d\u180f\u2800\U00016fe4\u3164\uffa0"
            and not "\ufe00" <= c <= "\ufe0f"
            and not "\U000e0100" <= c <= "\U000e01ef"
            and not "\U0001d173" <= c <= "\U0001d182")
            ).casefold().split())
        if key not in seen:
            seen.add(key); out.append(item)
    return out


def _fit(text: str, limit: int = 10000) -> str:
    # Agent-generated question/evidence wraps stored text with a
    # prefix ("knowledge: ", "agent: ", ticket repr): a field at
    # the store's 10,000-char cap plus any prefix overflowed the
    # same cap at record_decision and crashed a legitimate run
    # (probe: 10,000-char ticket / knowledge title / prior choice).
    # Truncate the wrapped line with an explicit marker; the full
    # source record stays in the store under its own id.
    if len(text) <= limit:
        return text
    marker = " ...[truncated]"
    return text[:limit - len(marker)] + marker


def _one_line(text: str) -> str:
    # Brief lines are parsed by eye as "- [agent] q -> choice"; a
    # newline inside memory/choice text must not forge extra
    # decision lines in the handoff brief.
    text = re.sub(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|"
                  r"\][^\x07\x1b]*(?:\x07|\x1b\\))", "", str(text))
    joined = "\\n".join(text.splitlines()) or text
    # ANSI escapes / bidi overrides in stored text must not repaint
    # the terminal brief into a forged approval line. Zalgo mark
    # stacks (content fields have no run cap) obscured the brief
    # line the same way they obscured the audit page (probe):
    # cap displayed combining-mark runs at three, as identity does.
    kept = (" " if c == "\t" else c for c in joined
                   if unicodedata.category(c) not in ("Cc", "Cf", "Co", "Cn", "Me")
                   and c not in "\u115f\u1160\u17b4\u17b5\u034f"
                                 "\u180b\u180c\u180d\u180f\u2800\U00016fe4\u3164\uffa0"
                   and not "\ufe00" <= c <= "\ufe0f"
                   and not "\U000e0100" <= c <= "\U000e01ef"
                   and not "\U0001d173" <= c <= "\U0001d182")
    out, run = [], 0
    for c in kept:
        run = run + 1 if unicodedata.category(c).startswith("M") else 0
        if run <= 3:
            out.append(c)
    return "".join(out)


def _surface_norm(surface: str) -> str:
    # Agents must read the same surface the store recall/display paths
    # see: invisible/default-ignorable chars inside a word
    # ("check\u200bout", "ruled\u200b out") split the term/phrase for
    # raw substring checks while rendering identically, so a retracted
    # memory classified known-pattern and a real ticket triaged away
    # (probe). Strip the same invisible set as _one_line, expand
    # "n't" contractions ("don't use"/"isn't the cause" evaded the
    # negation list, probe), treat -/_ as spaces and collapse
    # whitespace ("ruled  out"/"ruled\nout"/"ruled_out" all evaded).
    text = re.sub(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|"
                  r"\][^\x07\x1b]*(?:\x07|\x1b\\))", "", str(surface))
    # Whitespace controls are word separators, not invisibles:
    # stripping "\n" outright glued "ruled\nout" into "ruledout".
    # NFKC, not NFC: a fullwidth ticket/memory ("ｃｈｅｃｋｏｕｔ
    # ５ｘｘ") reads as checkout 5xx but triaged / never matched
    # (probe); compatibility folding aligns classification with
    # what a human reads, same as store recall norm.
    text = "".join(" " if c in "\t\n\r\v\f" else c
                   for c in unicodedata.normalize("NFKC", text)
                   if c in "\t\n\r\v\f"
                   or unicodedata.category(c)
                   not in ("Cc", "Cf", "Co", "Cn", "Me")
                   and c not in "\u115f\u1160\u17b4\u17b5\u034f"
                                 "\u180b\u180c\u180d\u180f\u2800"
                                 "\U00016fe4\u3164\uffa0"
                   and not "\ufe00" <= c <= "\ufe0f"
                   and not "\U000e0100" <= c <= "\U000e01ef"
                   and not "\U0001d173" <= c <= "\U0001d182")
    # Curly/modifier apostrophes render as the ASCII mark:
    # "fool\u2019s errand" evaded the phrase list while
    # "fool's errand" negated (probe). Fold them before the
    # n't expansion so every apostrophe phrase matches.
    text = text.casefold()
    for apos in "\u2019\u2018\u02bc\u2032\u00b4`":
        text = text.replace(apos, "'")
    text = text.replace("n't", " not")
    return " ".join(re.sub(r"[-_]+", " ", text).split())


def _all_terms(surface: str, terms: list[str]) -> bool:
    # Recall is OR-ranked: a shared memory mentioning only "checkout"
    # (a redesign note) or only "5xx" (another API) must not classify
    # this ticket as the known checkout-5xx pattern (probe). The
    # pattern claim requires every term in one memory/doc, as whole
    # words: substring hits ("precheckout", "15xx", "checkout5xx")
    # classified unrelated tickets as the pattern (probe).
    low = _surface_norm(surface)
    return all(re.search(r"(?<![a-z0-9])" + re.escape(
        _surface_norm(t)) + r"(?![a-z0-9])", low)
        for t in terms)


_NEGATED = ("ruled out", "ruled-out", "do not use", "not related",
            "unrelated", "no longer", "superseded", "retracted",
            "false alarm", "not 5xx", "no checkout 5xx",
            "fix failed", "do not reuse", "escalate immediately",
            # "gateway timeout is not the cause" asserted the root
            # cause at 0.85 and taught it shared (probe); a negated
            # root-cause choice also still approved (probe).
            "not the cause", "not caused by", "not responsible",
            "no evidence",
            # "pattern withdrawn / obsolete / debunked / does not
            # apply" memories still classified known-pattern (probe).
            "withdrawn", "obsolete", "debunked", "does not apply",
            "do not apply", "never happened", "not applicable",
            # "gateway timeout excluded/refuted/disproven", a
            # "misdiagnosis" or "pattern is incorrect" memory/runbook
            # still asserted the root cause and approved (probe);
            # ticket-side "not checkout / no checkout issue /
            # checkout is fine, billing 5xx" classified as the
            # checkout pattern because the negation named the
            # symptom, not the pattern (probe).
            "excluded", "refuted", "disproven", "misdiagnosis",
            "incorrect", "not checkout", "not a checkout",
            "no checkout", "checkout is fine",
            # "pattern irrelevant / dismissed as false positive /
            # invalidated / not reproducible / red herring / myth"
            # memories and runbooks still classified known-pattern
            # and asserted the root cause at 0.85 (probe). Avoid
            # bare "wrong/stale/deprecated": a runbook saying the
            # timeout setting is wrong affirms the cause.
            "irrelevant", "false positive", "invalidated",
            "not reproducible", "cannot reproduce", "red herring",
            "dismissed", "do not follow", "is a myth",
            # "was spurious / a phantom alert / not real / never
            # existed / proven false / a false claim / hallucinated
            # / bogus / did not happen / never occurred / fabricated"
            # memories still classified known-pattern (probe). Keep
            # "was/is spurious|bogus" phrasal: bare "spurious
            # retries caused it" affirms a cause.
            "was spurious", "is spurious", "phantom alert",
            "not real", "never existed", "proven false",
            "false claim", "hallucinated", "was bogus", "is bogus",
            "did not happen", "never occurred", "was fabricated",
            "is fabricated", "not genuine",
            # "hypothesis rejected / evidence contradicts / is
            # unfounded|baseless|groundless / mistaken diagnosis /
            # not confirmed / could not reproduce / proved wrong"
            # memories still classified known-pattern and a root
            # cause so qualified still approved (probe). Phrasal
            # "is unfounded" etc.: bare adjectives could sit in an
            # affirming clause ("unfounded fear, cause confirmed").
            "hypothesis rejected", "evidence contradicts",
            "not supported by evidence", "is unfounded",
            "was unfounded", "is baseless", "was baseless",
            "is groundless", "groundless alert",
            "mistaken diagnosis", "not confirmed", "unconfirmed",
            "could not reproduce", "unable to reproduce",
            "proved wrong", "proven wrong",
            # Approver: "timeout setting is correct, do not change
            # it" approved the change it forbade (probe).
            "setting is correct", "do not change",
            # "theory discredited / claim unsubstantiated /
            # unsupported by data / gateway wrongly blamed, not to
            # blame, exonerated, cleared of blame / diagnosis
            # walked back, overturned, erroneous / turned out
            # false / no basis / lacking evidence / misattributed"
            # memories still classified known-pattern (probe).
            # Phrasal "unsupported by": bare "unsupported retries
            # caused it" affirms a cause.
            "discredited", "unsubstantiated", "unsupported by",
            "wrongly blamed", "not to blame", "exonerated",
            "cleared of blame", "walked back", "turned out false",
            "no basis", "lacking evidence", "overturned",
            "misattribution", "misattributed", "blamed in error",
            "erroneous diagnosis",
            # "was a false lead / a dead end / not the culprit /
            # vindicated / does not hold up / pure coincidence /
            # in the clear / scapegoated / no link / monitoring
            # glitch / innocent / acquitted / wild goose chase /
            # blind alley / falls apart" memories still classified
            # known-pattern (probe). Article-phrasal where bare
            # nouns could affirm ("dead end route caused it").
            "a false lead", "a dead end", "not the culprit",
            "vindicated", "does not hold up", "pure coincidence",
            "mere coincidence", "in the clear", "scapegoated",
            "no link", "monitoring glitch", "attributed to noise",
            "is innocent", "was innocent", "acquitted",
            "wild goose chase", "a blind alley", "falls apart",
            # "no smoking gun / theory collapsed / hypothesis or
            # prediction failed / did not pan out / barking up the
            # wrong tree / false trail / evidence points elsewhere
            # / not guilty / gateway cleared / misleading lead /
            # bum steer / smoke without fire / exoneration / theory
            # abandoned / charges dropped" memories still classified
            # known-pattern (probe). Phrasal "gateway cleared" and
            # "not supported": bare "cleared/supported" can affirm
            # ("cache cleared, cause confirmed").
            "no smoking gun", "theory collapsed",
            "hypothesis failed", "prediction failed",
            "did not pan out", "barking up the wrong tree",
            "false trail", "evidence points elsewhere",
            "points elsewhere", "not guilty", "gateway cleared",
            "misleading lead", "bum steer", "smoke without fire",
            "exoneration", "theory abandoned", "abandoned theory",
            "charges dropped", "unsupported claim", "not supported",
            # "pattern is a mirage/illusion/urban legend/hoax/fake
            # news/placebo, was made up, is imaginary/fictitious/
            # nonexistent, does not exist, no such pattern, does
            # not hold water/add up, evidence thin/flimsy/shaky/
            # inconclusive, only anecdotal, not the real cause,
            # cause/blame/fault lies elsewhere, gateway blameless/
            # off the hook/had nothing to do with it/played no
            # role/was not involved, no connection to the gateway,
            # timeout had no effect, cause unknown/undetermined,
            # jury still out, unproven, cannot be confirmed, fails
            # to explain" memories still classified known-pattern
            # (probe). Phrasal throughout: bare "dead/unknown/thin"
            # can affirm ("dead gateway caused it").
            "is a mirage", "is an illusion", "urban legend",
            "is a hoax", "fake news", "was made up", "was invented",
            "is imaginary", "is fictitious", "is nonexistent",
            "does not exist", "no such pattern",
            "never was a pattern", "does not hold water",
            "does not add up", "evidence is thin",
            "evidence is flimsy", "evidence is shaky",
            "evidence is inconclusive", "only anecdotal",
            "anecdotal only", "correlation is not causation",
            "not the real cause", "cause lies elsewhere",
            "blame lies elsewhere", "fault lies elsewhere",
            "is blameless", "off the hook", "theory is dead",
            "pattern is dead", "is a placebo", "is superstition",
            "conspiracy theory", "had nothing to do with",
            "played no role", "was not involved",
            "no connection to", "timeout had no effect",
            "changing the timeout did nothing",
            "timeout change had no impact",
            "fixing the timeout did not help",
            "cause remains unknown", "cause unknown",
            "cause undetermined", "jury is still out",
            "remains unproven", "not proven",
            "cannot be confirmed", "fails to explain",
            "does not explain", "explanation fails",
            "theory fails", "does not account for",
            # "pattern off the table / does not hold / smoke and
            # mirrors / house of cards / built on sand / wishful
            # thinking / confirmation bias / cherry picked /
            # p hacking / data dredging / overfitted / post hoc /
            # just so story / no dice / back to square one"
            # memories still classified known-pattern (probe).
            "off the table", "does not hold", "smoke and mirrors",
            "house of cards", "built on sand", "wishful thinking",
            "confirmation bias", "cherry picked", "p hacking",
            "data dredging", "overfitted", "post hoc",
            "just so story", "no dice", "back to square one",
            # "grasping at straws / just noise not signal /
            # statistical fluke / random chance / spurious
            # correlation / sample too small / fishing expedition
            # / shot in the dark / coin flip / does not stand up
            # / on shaky ground / circumstantial at best / guilty
            # by association / after, not because of" memories
            # still classified known-pattern (probe). Phrasal:
            # bare "noise/fluke/chance" can affirm a cause.
            "grasping at straws", "just noise", "noise not signal",
            "statistical fluke", "was a fluke", "is a fluke",
            "random chance", "spurious correlation",
            "sample too small", "fishing expedition",
            "shot in the dark", "coin flip", "does not stand up",
            "on shaky ground", "circumstantial at best",
            "guilty by association", "not because of",
            # "selection/survivorship bias / look elsewhere /
            # multiple comparisons / regression to the mean / base
            # rate fallacy / confounded by / false discovery /
            # statistically insignificant / null result / failed to
            # replicate / irreproducible / outlier driven / within
            # margin of error / cry wolf / p hacked" memories still
            # classified known-pattern (probe). Phrasal throughout.
            "selection bias", "survivorship bias", "look elsewhere",
            "multiple comparisons", "regression to the mean",
            "base rate fallacy", "confounded by",
            "confounding variable", "false discovery",
            "statistically insignificant",
            "not statistically significant", "no significant effect",
            "null result", "failed to replicate",
            "replication failure", "does not replicate",
            "irreproducible", "outlier driven", "driven by outliers",
            "within margin of error", "cry wolf", "p hacked",
            # "garden path / fool's errand / snipe hunt / chasing
            # ghosts / figment / not worth chasing / going nowhere
            # / bum lead / led astray / distraction / diversion /
            # off the mark / non-issue / much ado about nothing /
            # storm in a teacup / overblown / blown out of
            # proportion / crying wolf / background noise / blip /
            # hiccup / gremlin / heisenbug / works on my machine /
            # not a bug / by design / working as intended /
            # expected behavior" memories still classified
            # known-pattern (probe). Phrasal throughout.
            "garden path", "fool's errand", "snipe hunt",
            "chasing ghosts", "a figment", "figment of",
            "not worth chasing", "going nowhere", "a bum lead",
            "led astray", "a distraction", "a diversion",
            "off the mark", "wide of the mark", "a non issue",
            "much ado about nothing", "storm in a teacup",
            "tempest in a teapot", "overblown", "was exaggerated",
            "is exaggerated", "blown out of proportion",
            "mountain out of a molehill", "crying wolf",
            "background noise", "a blip", "a hiccup",
            "gremlins", "a gremlin", "heisenbug",
            "works on my machine", "not a bug", "by design",
            "working as intended", "expected behavior",
            "expected behaviour",
            # "scapegoat / fall guy / not at fault / no fault found /
            # works as designed / intended behavior / wontfix /
            # not a defect / false assumption / mistaken identity /
            # different issue" memories still classified
            # known-pattern (probe). Phrasal throughout.
            "a scapegoat", "the scapegoat", "fall guy",
            "not at fault", "no fault found", "not our fault",
            "works as designed", "intended behavior",
            "intended behaviour", "wontfix", "won't fix",
            "not a defect", "no defect found",
            "false assumption", "wrong assumption",
            "mistaken identity", "a different issue",
            "a separate issue",
            # "phantom/spurious/bogus pattern or alert, false
            # trigger, ghost alert, smokescreen, straw man, paper
            # tiger, false flag, chasing shadows, witch hunt,
            # groupthink, cargo cult, snake oil, pseudoscience,
            # junk science, hall of mirrors, pipe/fever dream,
            # mass hysteria, moral panic, jumped to conclusions,
            # correlation does not imply causation, sampling/
            # observer/expectation bias, placebo effect, was a
            # measurement error, sensor/telemetry glitch, logging/
            # dashboard/metrics artifact, common misconception,
            # urban myth, apocryphal, tall/fairy tale, emperor has
            # no clothes, moving the goalposts, sleight of hand,
            # bait and switch, shell game, confidence trick"
            # memories still classified known-pattern (probe).
            # Phrasal where bare nouns could affirm an incident
            # ("alert fatigue/false dawn" deliberately excluded).
            "phantom pattern", "spurious pattern", "bogus pattern",
            "spurious alert", "bogus alert", "false trigger",
            "ghost alert", "hoax alert", "smokescreen",
            "smoke screen", "straw man", "strawman", "paper tiger",
            "false flag", "chasing shadows", "shadow boxing",
            "tilting at windmills", "witch hunt", "groupthink",
            "cargo cult", "snake oil", "pseudoscience",
            "junk science", "hall of mirrors", "pipe dream",
            "fever dream", "mass hysteria", "moral panic",
            "jumped to conclusions", "jumping to conclusions",
            "correlation does not imply causation",
            "sampling bias", "observer bias", "expectation bias",
            "placebo effect", "was a measurement error",
            "was measurement error", "sensor glitch",
            "telemetry glitch", "logging artifact",
            "dashboard artifact", "metrics artifact",
            "common misconception", "a misconception",
            "urban myth", "apocryphal", "tall tale", "fairy tale",
            "emperor has no clothes", "moving the goalposts",
            "sleight of hand", "bait and switch", "shell game",
            "confidence trick",
            # Verb/noun forms of covered retractions evaded the
            # past-participle list: "evidence disproves/refutes/
            # excludes/retracts/withdraws/invalidates/overturns/
            # exonerates/debunks", "retraction/withdrawal/
            # invalidation/dismissal issued", "misdiagnosed/
            # falsified/supersedes" memories still classified
            # known-pattern (probe). Plus cherry-picking (only
            # cherry-picked was listed), data snooping, garden
            # of forking paths, Texas sharpshooter, Simpson's
            # paradox, statistical/instrumentation/telemetry/
            # monitoring/measurement artifact, selection effect,
            # motivated reasoning, hindsight/recency/anchoring
            # bias, availability heuristic, base-rate neglect,
            # law of small numbers, observer/Hawthorne effect.
            "disproved", "disproves", "disproving", "refutes",
            "refuting", "excludes", "excluding", "retracts",
            "retracting", "retraction", "withdraws",
            "withdrawing", "withdrawal", "invalidates",
            "invalidating", "invalidation", "overturns",
            "overturning", "exonerates", "exonerating",
            "misdiagnosed", "falsified", "falsifies",
            "dismissal", "supersedes", "superseding", "debunks",
            "debunking", "cherry picking", "data snooping",
            "garden of forking paths", "texas sharpshooter",
            "simpson's paradox", "statistical artifact",
            "instrumentation error", "instrumentation artifact",
            "telemetry artifact", "monitoring artifact",
            "measurement artifact", "selection effect",
            "motivated reasoning", "hindsight bias",
            "recency bias", "anchoring bias",
            "availability heuristic", "base rate neglect",
            "law of small numbers", "observer effect",
            "hawthorne effect",
            # Causal-link / bias-fallacy / rescission families
            # evaded the list: "no causal link, mere association,
            # publication/reporting/attrition/measurement bias,
            # ecological/regression/gambler's fallacy, clustering
            # illusion, multiple testing, file drawer, rescinded/
            # revoked/repudiated/recanted, correction issued,
            # results inconclusive, spurious finding/association,
            # phantom incident, bogus claim, fabricated report,
            # hallucination, made up story, false narrative,
            # wrong conclusion, flawed analysis, pure speculation"
            # memories still classified known-pattern (probe).
            # Phrasal where bare words can affirm a real cause
            # ("data leakage/bad data/sensor drift" excluded).
            "no causal link", "not causally related",
            "causality not established", "mere association",
            "association only", "publication bias",
            "reporting bias", "attrition bias", "lead time bias",
            "immortal time bias", "measurement bias",
            "detection bias", "recall bias", "volunteer bias",
            "ecological fallacy", "regression fallacy",
            "gambler's fallacy", "narrative fallacy",
            "clustering illusion", "multiple testing",
            "file drawer", "berkson's paradox",
            "rescinded", "rescinds", "revoked", "annulled",
            "repudiated", "disavowed", "recanted",
            "backtracked", "correction issued", "erratum issued",
            "results inconclusive", "findings inconclusive",
            "not conclusive", "inconclusive evidence",
            "spurious finding", "spurious association",
            "spurious result", "phantom incident",
            "phantom outage", "bogus claim", "bogus report",
            "fabricated report", "hallucination",
            "made up story", "false narrative",
            "wrong conclusion", "mistaken conclusion",
            "erroneous conclusion", "flawed analysis",
            "flawed methodology", "pure speculation",
            # Ops-disposition dismissals evaded the list:
            # "not actionable / no action needed / informational
            # only / benign or harmless pattern / no or zero
            # impact / never recurred / stale, outdated,
            # deprecated or retired pattern, runbook or alert /
            # do not escalate or page / not an incident or
            # outage / false page / alert misfired / triggered,
            # fired or sent in error / test or drill alert"
            # memories still classified known-pattern (probe).
            # Phrasal throughout: bare "stale/benign/test" can
            # affirm ("stale cache caused it", "test failed").
            "not actionable", "no action needed",
            "no action required", "informational only",
            "for information only", "benign pattern",
            "benign finding", "harmless pattern",
            "no customer impact", "no user impact",
            "zero impact", "never recurred",
            "has not recurred", "did not recur",
            "no recurrence", "stale alert", "stale pattern",
            "outdated runbook", "runbook outdated",
            "deprecated runbook", "pattern retired",
            "retired pattern", "alert retired",
            "monitor retired", "do not escalate",
            "do not page", "not pageable",
            "not an incident", "not an outage",
            "false page", "alert misfired",
            "misfired alert", "triggered in error",
            "fired in error", "sent in error",
            "test alert", "test notification",
            "drill alert",
            # Tracker-disposition / governance-veto / null-result
            # dismissals evaded the list: "closed as duplicate,
            # invalid or not planned, marked duplicate, self
            # resolved, transient issue, vetoed, do not ship,
            # hold the release, freeze the deploy, blocked by
            # compliance, confidence interval includes zero,
            # effect size is zero, not significant, within normal
            # variation, explained by seasonality, known
            # limitation, accepted risk, clock skew, timezone or
            # backfill artifact, legacy behavior" memories still
            # classified known-pattern and a vetoed root cause
            # still approved (probe). Phrasal throughout: bare
            # "duplicate/transient/legacy" can affirm a cause.
            "closed as duplicate", "marked duplicate",
            "duplicate ticket", "closed as invalid",
            "resolved as invalid", "status invalid",
            "closed as not planned", "not planned",
            "closed as works for me", "self resolved",
            "resolved itself", "went away on its own",
            "transient issue", "transient alert",
            "transient error", "vetoed", "do not ship",
            "hold the release", "freeze the deploy",
            "blocked by compliance",
            "confidence interval includes zero",
            "effect size is zero", "zero effect size",
            "bayes factor favors the null", "not significant",
            "within normal variation", "normal variation",
            "expected variance", "explained by seasonality",
            "known limitation", "documented limitation",
            "accepted risk", "risk accepted", "clock skew",
            "timezone artifact", "daylight saving artifact",
            "backfill artifact", "historical artifact",
            "legacy behavior", "legacy behaviour",
            # Artificial-traffic / already-resolved dismissals
            # evaded the list: "synthetic/test/simulated/shadow/
            # load-test traffic, chaos experiment, game day, fire
            # drill, synthetic probe" (not real users), "canary
            # was clean, rollback fixed it, hotfix shipped, patch
            # deployed, mitigation in place, workaround applied"
            # (already resolved), "already tracked, documented
            # behavior, spec compliant" memories still classified
            # known-pattern (probe). Phrasal throughout: bare
            # "synthetic/shadow/rollback/hotfix" can affirm a
            # cause ("shadow writes caused it").
            "synthetic traffic", "test traffic",
            "simulated traffic", "shadow traffic",
            "load test traffic", "chaos experiment",
            "game day exercise", "fire drill",
            "synthetic probe", "canary was clean",
            "rollback fixed it", "hotfix shipped",
            "patch deployed", "mitigation in place",
            "workaround applied", "already tracked",
            "documented behavior", "documented behaviour",
            "spec compliant", "specification compliant",
            # Statistical-inference dismissals evaded the list:
            # "correlation not causation, anecdotal evidence,
            # single anecdote, not replicated, sample size of
            # one, unverified rumor, hearsay only, underpowered
            # study, no control group" memories still classified
            # known-pattern (probe; the bias/confounded/regression
            # cousins were already covered). Phrasal throughout:
            # bare "rumor/anecdote/control group" can affirm.
            "correlation not causation",
            "correlation is not causation",
            "correlation does not imply causation",
            "anecdotal evidence", "single anecdote",
            "anecdote only", "not replicated",
            "sample size of one", "sample size one",
            "n of one", "unverified rumor", "unverified rumour",
            "hearsay only", "pure hearsay", "underpowered",
            "no control group", "lacking a control group",
            "without a control group",
            # Hypothetical/example framing evaded the list:
            # "purely hypothetical / thought experiment / for the
            # sake of argument / fictional|training example"
            # memories asserted no real pattern yet classified
            # known-pattern (probe). Phrasal throughout: bare
            # "hypothesis/theory/example" can affirm ("hypothesis
            # confirmed", "theory confirmed by logs").
            "hypothetically speaking", "purely hypothetical",
            "hypothetical scenario", "hypothetical only",
            "suppose for a moment", "assuming for argument",
            "for the sake of argument", "thought experiment",
            "counterfactual only", "what if scenario",
            "in theory only", "theoretically speaking",
            "speculative scenario", "imagined scenario",
            "fictional example", "illustrative example",
            "training example", "example scenario only",
            # Pending-investigation / provisional-diagnosis framing
            # evaded the list: "under investigation / root cause
            # pending|tbd / awaiting logs|confirmation / not yet
            # confirmed / tentative|preliminary|provisional
            # diagnosis" memories assert no established pattern
            # yet classified known-pattern (probe). Phrasal
            # throughout: bare "pending/investigation/tentative"
            # can affirm ("pending retries caused it",
            # "investigation confirmed the timeout").
            "under investigation", "investigation ongoing",
            "investigation is ongoing", "still investigating",
            "pending investigation", "investigation pending",
            "root cause pending", "root cause tbd", "cause tbd",
            "cause pending", "diagnosis pending",
            "to be determined", "awaiting logs",
            "awaiting confirmation", "pending confirmation",
            "not yet confirmed", "yet to be confirmed",
            "tentative diagnosis", "preliminary diagnosis",
            "provisional diagnosis", "preliminary finding",
            "tentative conclusion", "provisional conclusion",
            "unverified hypothesis",
            # No-impact / within-tolerance dismissals evaded:
            # "within tolerance|SLA, harmless|benign error,
            # normal operation, nothing broken, cosmetic only"
            # memories assert no incident yet classified
            # known-pattern (probe). Phrasal throughout: bare
            # "tolerance/impact/healthy" can affirm ("tolerance
            # exceeded", "impact confirmed").
            "within tolerance", "within sla",
            "within error budget", "below alert threshold",
            "normal variance", "acceptable risk",
            "tolerated behavior", "cosmetic only",
            "minor issue only", "negligible impact",
            "harmless error", "benign error",
            "expected error", "normal operation",
            "operating normally", "system healthy",
            "all clear", "nothing to fix",
            "nothing broken", "working correctly",
            "functioning normally", "behaves correctly",
            "no user impact", "no customer impact",
            # Expired/outdated/archival staleness evaded the list:
            # "expired memory|pattern|runbook, outdated|obsolete
            # guidance, archived incident, historical|reference
            # only, no longer valid|accurate|true, stale memory"
            # memories assert the pattern record itself is no
            # longer current yet classified known-pattern (probe).
            # Phrasal throughout: bare "expired/outdated/stale"
            # can affirm a cause ("expired certificate caused
            # it", "outdated gateway firmware timed out").
            "expired memory", "memory expired",
            "expired pattern", "pattern expired",
            "expired runbook", "runbook expired",
            "expired guidance", "guidance expired",
            "outdated information", "outdated guidance",
            "obsolete runbook", "obsolete guidance",
            "obsolete pattern", "archived incident",
            "archived pattern", "historical only",
            "for reference only", "reference only",
            "no longer valid", "no longer accurate",
            "no longer true", "formerly true",
            "out of date guidance", "deprecated pattern",
            "pattern deprecated", "retired runbook",
            "stale information", "stale memory",
            "stale guidance", "ancient history",
            # Ignore/forget/delete-this-record and reliability
            # warnings evaded the list: "ignore|disregard|forget|
            # delete this memory|record|pattern, do not rely on
            # this, unreliable|corrupted|poisoned memory, do not
            # trust this, from an untrusted source" memories
            # assert the record itself must not be reused yet
            # classified known-pattern (probe). Object-specific
            # throughout: bare "ignore/forget/delete/untrusted"
            # can affirm ("ignore this warning", "untrusted
            # source traffic caused it", "delete this cache").
            "ignore this memory", "ignore this record", "ignore this pattern",
            "ignore this note", "ignore this entry", "please ignore this",
            "disregard this memory", "disregard this record", "disregard this pattern",
            "disregard this note", "forget this memory", "forget this pattern",
            "forget this record", "delete this memory", "delete this record",
            "delete this pattern", "do not rely on this", "not reliable",
            "unreliable memory", "unreliable record", "unreliable source",
            "inaccurate record", "inaccurate memory", "record contains errors",
            "memory contains errors", "corrupted memory", "corrupted record",
            "poisoned memory", "memory poisoning", "do not trust this",
            "cannot be trusted", "not trustworthy", "from an untrusted source")


def _negated(surface: str) -> bool:
    # A shared memory that explicitly retracts the pattern ("checkout
    # 5xx was ruled out...") contains both terms but must not classify
    # the next ticket as the known pattern (probe).
    low = _surface_norm(surface)
    # Double negation affirms: "was NOT ruled out" / "not unrelated" /
    # "cannot be ruled out" suppressed a real pattern (probe). Remove
    # those spans before phrase matching; a second real negation
    # elsewhere in the text still counts.
    # "no longer ruled out" withdraws the retraction itself and
    # affirms the same way (probe 2027-01-01 19:14); "no longer
    # valid" is not in the affirmed list and still negates.
    # Probe 2027-01-01 19:22: auxiliary/adverb between "not" and
    # the affirmed phrase ("has not been / not yet / not at all
    # ruled out") evaded the span removal and suppressed a pattern.
    low = re.sub(r"\b(?:not|never|cannot|can not|no longer)"
                 r"(?: yet| at all| been| be)*"
                 r"(?: a| an| just)? (?:ruled out|unrelated|false alarm"
                 r"|superseded|retracted|false positive|irrelevant"
                 r"|red herring|false claim|phantom alert"
                 r"|hallucinated|spurious|bogus|unfounded|baseless"
                 r"|groundless|unconfirmed|mistaken diagnosis"
                 r"|discredited|unsubstantiated|overturned"
                 r"|exonerated|misattributed|false lead|dead end"
                 r"|coincidence|blind alley|wild goose chase"
                 r"|false trail|misleading lead|bum steer"
                 r"|mirage|illusion|urban legend|hoax|placebo"
                 r"|superstition|conspiracy theory|fluke"
                 r"|coin flip|fishing expedition"
                 r"|shot in the dark|noise|selection bias"
                 r"|survivorship bias|false discovery|null result"
                 r"|replication failure|garden path|snipe hunt"
                 r"|figment|distraction|diversion|blip|hiccup"
                 r"|gremlin|heisenbug|non issue|scapegoat"
                 r"|fall guy|smokescreen|smoke screen|straw man"
                 r"|paper tiger|false flag|phantom pattern"
                 r"|spurious pattern|ghost alert|measurement error"
                 r"|urban myth|misconception|witch hunt|groupthink"
                 r"|pipe dream|fever dream|retraction|withdrawal"
                 r"|invalidation|dismissal|cherry picking"
                 r"|data snooping|statistical artifact"
                 r"|selection effect|hindsight bias"
                 r"|spurious finding|spurious association"
                 r"|publication bias|ecological fallacy"
                 r"|mere association|flawed analysis"
                 r"|false narrative|hallucination"
                 r"|bogus claim|benign pattern|harmless pattern"
                 r"|stale pattern|retired pattern|false page"
                 r"|test alert|drill alert|no causal link"
                 r"|duplicate|transient issue|vetoed"
                 r"|synthetic traffic|test traffic|shadow traffic"
                 r"|simulated traffic|fire drill|chaos experiment"
                 r"|synthetic probe|documented behavior"
                 r"|anecdotal evidence|single anecdote|hearsay"
                 r"|underpowered|unverified rumor"
                 r"|hypothetical|thought experiment"
                 r"|fictional example|illustrative example"
                 r"|training example|speculative scenario"
                 r"|under investigation|tentative diagnosis"
                 r"|preliminary diagnosis|provisional diagnosis"
                 r"|unverified hypothesis|pending confirmation"
                 r"|harmless error|benign error|within tolerance"
                 r"|within sla|normal operation|nothing broken"
                 r"|cosmetic only|negligible impact|acceptable risk"
                 r"|expired memory|expired pattern|obsolete runbook"
                 r"|archived incident|historical only|reference only"
                 r"|outdated information|stale memory"
                 r"|deprecated pattern|ancient history"
                 r"|unreliable memory|unreliable record"
                 r"|corrupted memory|corrupted record"
                 r"|poisoned memory|inaccurate record"
                 r"|inaccurate memory|memory poisoning"
                 r"|rescinded|hallucination)\b",
                 "affirmed", low)
    return any(_surface_norm(phrase) in low for phrase in _NEGATED)


def _negated_about(surface: str, terms: list[str]) -> bool:
    # Negation scope is the clause, not the whole text: "checkout 5xx
    # confirmed. Unrelated billing banner also shown." suppressed a
    # real pattern (probe), while a retraction in the same clause as
    # the pattern terms must still count. Tags ride in the same
    # own clause (callers join with " ; "): a strong "false alarm"
    # tag still negates, a bare weak tag still negates, but tags
    # must not merge into the text's last clause and lend it
    # pattern terms (probe: comma clause + tags suppressed).
    # A strong retraction in a later clause ("payment gateway
    # timeout, but ruled out" / "...confirmed. It was retracted")
    # names no pattern term yet retracts the claim; weak scope
    # words ("unrelated billing banner") do not.
    strong = ("ruled out", "false alarm", "false positive",
              "do not use", "do not reuse", "do not follow",
              "superseded", "retracted", "withdrawn", "excluded",
              "refuted", "disproven", "debunked", "invalidated",
              "red herring", "not the cause", "spurious", "phantom",
              "false claim", "hallucinated", "bogus", "not real",
              "never existed", "proven false", "did not happen",
              "never occurred", "fabricated", "hypothesis rejected",
              "evidence contradicts", "unfounded", "mistaken diagnosis",
              "not confirmed", "proved wrong", "proven wrong",
              "discredited", "unsubstantiated", "overturned",
              "exonerated", "misattributed", "walked back",
              "false lead", "dead end", "vindicated", "acquitted",
              "scapegoated", "in the clear", "wild goose chase",
              "blind alley", "does not hold up", "falls apart",
              "not the culprit", "coincidence", "no smoking gun",
              "theory collapsed", "hypothesis failed",
              "prediction failed", "did not pan out", "wrong tree",
              "false trail", "points elsewhere", "not guilty",
              "misleading lead", "bum steer", "smoke without fire",
              "exoneration", "theory abandoned", "abandoned theory",
              "charges dropped", "unsupported claim",
              "mirage", "illusion", "urban legend", "hoax",
              "fake news", "was made up", "imaginary", "fictitious",
              "nonexistent", "does not exist", "no such pattern",
              "hold water", "blameless", "off the hook",
              "theory is dead", "pattern is dead", "placebo",
              "superstition", "conspiracy theory",
              "nothing to do with", "played no role",
              "not involved", "no connection", "cause unknown",
              "cause undetermined", "inconclusive", "unproven",
              "not proven", "fails to explain", "does not explain",
              "off the table", "does not hold", "smoke and mirrors",
              "house of cards", "built on sand", "wishful thinking",
              "confirmation bias", "cherry picked", "p hacking",
              "data dredging", "overfitted", "post hoc",
              "just so story", "no dice", "back to square one",
              "grasping at straws", "just noise", "fluke",
              "random chance", "spurious correlation",
              "sample too small", "fishing expedition",
              "shot in the dark", "coin flip",
              "does not stand up", "shaky ground",
              "circumstantial", "guilty by association",
              "not because of", "selection bias",
              "survivorship bias", "look elsewhere",
              "multiple comparisons", "regression to the mean",
              "base rate fallacy", "confounded",
              "false discovery", "statistically insignificant",
              "no significant effect", "null result",
              "failed to replicate", "replication failure",
              "does not replicate", "irreproducible",
              "outlier driven", "driven by outliers",
              "margin of error", "cry wolf", "p hacked",
              "garden path", "fool's errand", "snipe hunt",
              "chasing ghosts", "figment", "not worth chasing",
              "going nowhere", "bum lead", "led astray",
              "distraction", "diversion", "off the mark",
              "non issue", "much ado", "teacup", "teapot",
              "overblown", "crying wolf", "blip", "hiccup",
              "gremlin", "heisenbug", "works on my machine",
              "not a bug", "by design", "working as intended",
              "expected behavior", "expected behaviour",
              "scapegoat", "fall guy", "not at fault",
              "no fault found", "works as designed",
              "intended behavior", "wontfix", "not a defect",
              "false assumption", "mistaken identity",
              "different issue", "separate issue",
              "phantom pattern", "spurious pattern",
              "bogus pattern", "spurious alert", "bogus alert",
              "false trigger", "ghost alert", "hoax alert",
              "smokescreen", "smoke screen", "straw man",
              "strawman", "paper tiger", "false flag",
              "chasing shadows", "shadow boxing",
              "tilting at windmills", "witch hunt", "groupthink",
              "cargo cult", "snake oil", "pseudoscience",
              "junk science", "hall of mirrors", "pipe dream",
              "fever dream", "mass hysteria", "moral panic",
              "jumped to conclusions", "jumping to conclusions",
              "does not imply causation", "sampling bias",
              "observer bias", "expectation bias",
              "placebo effect", "measurement error",
              "sensor glitch", "telemetry glitch",
              "logging artifact", "dashboard artifact",
              "metrics artifact", "misconception", "urban myth",
              "apocryphal", "tall tale", "fairy tale",
              "emperor has no clothes", "moving the goalposts",
              "sleight of hand", "bait and switch", "shell game",
              "confidence trick", "disproved", "disproves",
              "refutes", "excludes", "retracts", "retraction",
              "withdraws", "withdrawal", "invalidates",
              "invalidation", "overturns", "exonerates",
              "misdiagnosed", "falsified", "dismissal",
              "supersedes", "debunks", "cherry picking",
              "data snooping", "garden of forking paths",
              "texas sharpshooter", "simpson's paradox",
              "statistical artifact", "instrumentation error",
              "telemetry artifact", "monitoring artifact",
              "measurement artifact", "selection effect",
              "motivated reasoning", "hindsight bias",
              "recency bias", "anchoring bias",
              "availability heuristic", "base rate neglect",
              "law of small numbers", "observer effect",
              "hawthorne effect", "no causal link",
              "mere association", "publication bias",
              "ecological fallacy", "multiple testing",
              "rescinded", "repudiated", "recanted",
              "correction issued", "results inconclusive",
              "spurious finding", "phantom incident",
              "bogus claim", "hallucination",
              "false narrative", "flawed analysis",
              "pure speculation", "not actionable",
              "no action needed", "informational only",
              "benign pattern", "harmless pattern",
              "zero impact", "never recurred",
              "no recurrence", "stale pattern",
              "outdated runbook", "deprecated runbook",
              "pattern retired", "retired pattern",
              "do not escalate", "do not page",
              "not an incident", "not an outage",
              "false page", "alert misfired",
              "triggered in error", "test alert",
              "drill alert", "closed as duplicate",
              "marked duplicate", "closed as invalid",
              "resolved as invalid", "closed as not planned",
              "self resolved", "transient issue", "vetoed",
              "do not ship", "hold the release",
              "freeze the deploy", "blocked by compliance",
              "confidence interval includes zero",
              "effect size is zero", "not significant",
              "within normal variation",
              "explained by seasonality", "known limitation",
              "accepted risk", "clock skew",
              "timezone artifact", "backfill artifact",
              "legacy behavior", "legacy behaviour",
              "synthetic traffic", "test traffic",
              "simulated traffic", "shadow traffic",
              "load test traffic", "chaos experiment",
              "game day exercise", "fire drill",
              "synthetic probe", "canary was clean",
              "rollback fixed it", "hotfix shipped",
              "patch deployed", "mitigation in place",
              "workaround applied", "already tracked",
              "documented behavior", "spec compliant",
              "correlation not causation",
              "correlation is not causation",
              "anecdotal evidence", "single anecdote",
              "not replicated", "sample size of one",
              "unverified rumor", "unverified rumour",
              "hearsay only", "pure hearsay", "underpowered",
              "no control group", "without a control group",
              "hypothetically speaking", "purely hypothetical",
              "hypothetical scenario", "hypothetical only",
              "suppose for a moment", "assuming for argument",
              "for the sake of argument", "thought experiment",
              "imagined scenario",
              "counterfactual only", "what if scenario",
              "in theory only", "theoretically speaking",
              "speculative scenario", "fictional example",
              "illustrative example", "training example",
              "example scenario only", "under investigation",
              "investigation ongoing", "still investigating",
              "pending investigation", "investigation pending",
              "root cause pending", "root cause tbd",
              "cause pending", "diagnosis pending",
              "to be determined", "awaiting logs",
              "awaiting confirmation", "pending confirmation",
              "not yet confirmed", "yet to be confirmed",
              "tentative diagnosis", "preliminary diagnosis",
              "provisional diagnosis", "preliminary finding",
              "tentative conclusion", "provisional conclusion",
              "unverified hypothesis",
              "within tolerance", "within sla",
              "within error budget", "below alert threshold",
              "normal variance", "acceptable risk",
              "tolerated behavior", "cosmetic only",
              "minor issue only", "negligible impact",
              "harmless error", "benign error",
              "expected error", "normal operation",
              "operating normally", "system healthy",
              "all clear", "nothing to fix",
              "nothing broken", "working correctly",
              "functioning normally", "behaves correctly",
              "no user impact", "no customer impact",
              "expired memory", "memory expired",
              "expired pattern", "pattern expired",
              "expired runbook", "runbook expired",
              "expired guidance", "guidance expired",
              "outdated information", "outdated guidance",
              "obsolete runbook", "obsolete guidance",
              "obsolete pattern", "archived incident",
              "archived pattern", "historical only",
              "for reference only", "reference only",
              "no longer valid", "no longer accurate",
              "no longer true", "formerly true",
              "out of date guidance", "deprecated pattern",
              "pattern deprecated", "retired runbook",
              "stale information", "stale memory",
              "stale guidance", "ancient history",
              "ignore this memory", "ignore this record", "ignore this pattern",
              "ignore this note", "ignore this entry", "please ignore this",
              "disregard this memory", "disregard this record", "disregard this pattern",
              "disregard this note", "forget this memory", "forget this pattern",
              "forget this record", "delete this memory", "delete this record",
              "delete this pattern", "do not rely on this", "not reliable",
              "unreliable memory", "unreliable record", "unreliable source",
              "inaccurate record", "inaccurate memory", "record contains errors",
              "memory contains errors", "corrupted memory", "corrupted record",
              "poisoned memory", "memory poisoning", "do not trust this",
              "cannot be trusted", "not trustworthy", "from an untrusted source")
    # Clause breaks are not only ". ; but": a weak negation in a
    # comma/colon/question/dash/parenthesis clause naming another
    # topic ("checkout 5xx confirmed, unrelated billing banner")
    # suppressed the real pattern exactly as the sentence form
    # once did (probe). A bare weak clause ("checkout 5xx,
    # unrelated") still negates -- it names no other topic.
    bare = ("unrelated", "not related", "no longer", "do not use",
            "not applicable", "does not apply")
    # Strong phrases split by punctuation ("ruled/out",
    # "false\u2014alarm", "do/not/use", "not: the cause")
    # evaded both the substring list and clause scope, which
    # cut the phrase in half (probe). A strong retraction
    # across punctuation still retracts; weak scope words
    # keep clause scope below. Double-negated spans are
    # affirmed first, same as _negated.
    whole = _surface_norm(surface)
    # Probe 2027-01-01 19:18: punctuation-split double negation
    # ("no longer ruled/out", "not ruled/out", "no longer
    # false\u2014alarm") evaded this affirmed-span removal -- it
    # lacked "no longer" (added to _negated 19:14) and required a
    # plain space inside the phrase -- so the strong-phrase
    # pre-pass below negated a real pattern. Allow the same
    # punctuation separators inside affirmed phrases, and feed
    # the affirmed whole into the clause loop (clause splitting
    # on "/" would otherwise re-negate the left half).
    _sep = r"(?:\s*[/\u2014\u2013:;,.-]\s*|\s+)"
    whole = re.sub(r"\b(?:not|never|cannot|can not|no longer)"
                   r"(?: yet| at all| been| be)*"
                   r"(?: a| an| just)? (?:ruled" + _sep + r"out"
                   r"|false" + _sep + r"alarm"
                   r"|false" + _sep + r"positive|retraction|withdrawal"
                   r"|invalidation|dismissal|cherry" + _sep + r"picking"
                   r"|statistical" + _sep + r"artifact"
                   r"|selection" + _sep + r"effect)\b",
                   "affirmed", whole)
    # Separator must contain punctuation: plain-space phrases
    # keep the clause/double-negation path below ("not a
    # false lead" affirming must not pre-pass as negation).
    if any(re.search(r"(?<![a-z0-9])" + r"(?:\s*[/\u2014\u2013:;,.-]\s*)"
                     .join(re.escape(w) for w in phrase.split())
                     + r"(?![a-z0-9])", whole)
           for phrase in strong if " " in phrase):
        return True
    # Direct symptom negation (probe 2027-01-01): "checkout is NOT
    # returning 5xx" / "checkout timeout but no 5xx" classified
    # known-pattern -- the phrase list had "not 5xx" but no
    # negated-verb or "no 5xx" form. Clause-bounded so a later
    # clause affirming 5xx is not suppressed by an earlier denial
    # of something else; "not only ... 5xx" does not match (the
    # verb list is symptom verbs only).
    if re.search(r"\b(?:not|no longer|never)\s+(?:(?!only\b)\w+ly\s+)?"
                 r"(?:returning|showing|seeing|getting|hitting"
                 r"|producing|throwing|generating|reporting"
                 r"|experiencing)\b[^.;,]{0,40}?\b5xx\b", whole) \
            or re.search(r"\bno\s+(?:more\s+)?5xx\b", whole):
        return True
    for clause in re.split(r"[.;,:?!()\[\]/\u2014\u2013]|\bbut\b",
                           whole):
        if _negated(clause) and (clause.strip() in bare or any(
                re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])",
                          clause) for t in terms)
                or any(p in clause for p in strong)):
            return True
    return False


def _shared_retractions(store) -> list:
    # A later shared retraction must veto an earlier positive memory /
    # root-cause decision: with both in the store, intake still said
    # known-pattern and the approver still approved (probe) because
    # each path only filtered the retraction out of its own matches
    # and never let it override the stale positive.
    return [m for m in store.shared_memories()
            if _negated_about(m.text + " ; " + " ".join(m.tags),
                              ["checkout", "5xx", "gateway"])]



class IntakeAgent:
    name = "intake"

    def run(self, store: MemoryStore, ticket: str) -> Decision:
        if type(ticket) is not str or not ticket.strip():
            raise ValueError("ticket must be a non-blank string")
        try:
            ticket.encode("utf-8")
        except UnicodeEncodeError:
            # Lone surrogates would store via repr in the question
            # but fail evidence/export encoding later (probe).
            raise ValueError("ticket must be encodable text")
        # Unbounded ticket text lands verbatim in the decision
        # question/evidence and every audit export (probe: 200k).
        if len(ticket) > 10000:
            raise ValueError("ticket exceeds maximum length")
        # The ticket itself must be a checkout-5xx ticket: classifying
        # a billing/password ticket as a checkout pattern because the
        # agent never read the ticket is a fabricated decision (probe).
        if _negated_about(ticket, ["checkout", "5xx"]) or not _all_terms(ticket, ["checkout", "5xx"]):
            d = Decision(
                agent=self.name,
                question=_fit(f"How to classify ticket: {ticket!r}?"),
                choice="needs-triage: not a checkout 5xx ticket",
                evidence=[_fit(f"ticket negated or lacks checkout/5xx terms: {ticket}")],
                rejected=[{"option": "classify as checkout 5xx pattern",
                           "reason": "ticket does not report checkout 5xx"}],
                confidence=0.5,
            )
            store.record_decision(d)
            return d
        known = [m for m in store.search_memories(
            ["checkout", "5xx"], shared_only=True)
            if _all_terms(m.text + " ; " + " ".join(m.tags),
                          ["checkout", "5xx"])
            # Negation in tags counts too: text affirming the pattern
            # with a "false alarm" tag still classified known (probe).
            and not _negated_about(m.text + " ; " + " ".join(m.tags),
                                   ["checkout", "5xx", "gateway"])]
        # Newest word wins: a retraction newer than every positive
        # memory vetoes known-pattern; a positive reaffirmed after
        # the retraction restores it.
        retract = _shared_retractions(store)
        # Tie goes to the retraction: equal timestamps (historical
        # import) left the stale positive winning (probe).
        if known and retract and max(m.created_at for m in retract) \
                >= max(m.created_at for m in known):
            known = []
        choice = "known-pattern: checkout 5xx" if known else "new-pattern: checkout 5xx"
        d = Decision(
            agent=self.name,
            question=_fit(f"How to classify ticket: {ticket!r}?"),
            choice=choice,
            # Cap cited memories: an unbounded match list would
            # blow the decision trace (and the store evidence cap)
            # on a legitimate run; the count line stays exact.
            evidence=_unique_evidence(
                [f"shared memories matched: {len(known)}"]
                + [m.text for m in known[:20]]),
            rejected=[{"option": "route to billing queue",
                       "reason": "symptom is availability, not invoicing"}],
            memory_ids_used=[m.id for m in known[:20]],
            confidence=0.9 if known else 0.6,
        )
        store.record_decision(d)
        return d


class InvestigatorAgent:
    name = "investigator"

    def run(self, store: MemoryStore) -> Decision:
        # Require the gateway term too: a doc merely mentioning
        # "checkout timeout" (blog/marketing) asserted the gateway
        # root cause at 0.85 and promoted it shared (probe).
        docs = [d for d in store.search_knowledge(
                    ["checkout", "timeout", "gateway"])
                if _all_terms(d.title + " " + d.body,
                              ["checkout", "timeout", "gateway"])
                and not _negated_about(d.title + " " + d.body,
                                       ["checkout", "gateway", "timeout"])]
        # A shared retraction not superseded by a newer positive
        # memory vetoes the runbook too: investigator asserted the
        # withdrawn cause at 0.85 and promoted a fresh positive
        # memory, resurrecting it for intake/approver (probe).
        retract = _shared_retractions(store)
        vetoed = False
        if docs and retract:
            positive = [m for m in store.shared_memories()
                        if _all_terms(m.text + " ; " + " ".join(m.tags),
                                      ["checkout", "5xx"])
                        and not _negated_about(
                            m.text + " ; " + " ".join(m.tags),
                            ["checkout", "5xx", "gateway"])]
            if not positive or max(m.created_at for m in retract) \
                    >= max(m.created_at for m in positive):
                docs = []
                vetoed = True
        evidence = [_fit(f"knowledge: {d.title}") for d in docs[:20]]
        # No runbook hit must not assert a root cause at 0.85 or
        # promote it as shared memory (probe: empty store still
        # "learned" the timeout cause for the next shift).
        d = Decision(
            agent=self.name,
            question="Root cause of checkout 5xx?",
            choice="payment gateway timeout 2s causing cascading retries"
                   if docs else
                   "insufficient evidence: no runbook hit, escalate",
            evidence=_unique_evidence(evidence) or
                ["shared retraction vetoes runbook root cause"
                 if vetoed else
                 "no runbook hit in shared knowledge"],
            rejected=[
                {"option": "rollback deploy",
                 "reason": "runbook: rollback loses pricing fix; timeout fix is smaller"},
                {"option": "scale checkout pods",
                 "reason": "retries, not capacity, drive the load"},
            ],
            confidence=0.85 if docs else 0.3,
        )
        store.record_decision(d)
        if not docs:
            return d
        learned = MemoryItem(
            text="Checkout 5xx after deploy = check payment gateway "
                 "timeout (2s) before rollback.",
            source_agent=self.name, tags=["checkout", "5xx", "timeout"])
        # Re-running the investigator must not stack identical shared
        # memories (brief/match counts inflated each run, probe):
        # promote the existing copy instead of adding another.
        # Compare on the surface norm readers see, not NFC/casefold:
        # a reader-identical spelling (double space, fullwidth
        # initial, zero-width split) of the same lesson stacked a
        # second shared copy (probe), as with the approver's
        # status-post dedup below.
        existing = [m for m in store.search_memories(
            ["checkout", "5xx"], requester=self.name)
            if _surface_norm(m.text) == _surface_norm(learned.text)]
        if existing:
            # Any shared copy already teaches the next shift: the
            # search ranking put a private own copy first (id
            # tie-break) and promoting it stacked a second identical
            # shared memory beside the shared one (probe).
            if not any(m.shared for m in existing):
                store.promote_memory(existing[0].id)
        else:
            store.add_memory(learned)
            store.promote_memory(learned.id)   # private -> shared memory
        return d


class ApproverAgent:
    name = "approver"

    def run(self, store: MemoryStore) -> Decision:
        # Exclude own prior approvals: re-running the approver cited
        # its own earlier approval as evidence (circular audit, probe).
        prior = [d for d in store.decisions()
                 if unicodedata.normalize("NFC", d.agent).casefold()
                 != self.name]
        # Approval requires an investigator root-cause decision:
        # approving on an empty store or after a needs-triage intake
        # fabricated an approval with a status post (probe).
        # Latest investigator decision must be the root-cause claim
        # itself at investigator confidence: an earlier root cause
        # superseded by a later abstention, or any investigator
        # choice ("banana", conf 0.1), still approved (probe).
        inv = [d for d in prior
               if unicodedata.normalize("NFC", d.agent).casefold()
               == InvestigatorAgent.name]
        # Case/space variants of the same root-cause claim ("Payment
        # gateway timeout...") must approve identically (probe).
        # Negation scope is the clause here too: "payment gateway
        # timeout confirmed. Unrelated billing banner" was refused
        # approval (probe), while a negation in the root-cause
        # clause itself still blocks.
        # Word boundary: "payment gateway timeouts are fine,
        # billing is the cause" startswith-matched and approved
        # (probe); the claim must name the timeout itself.
        root = inv[-1:] if inv and re.match(
            r"payment gateway timeout(?![a-z0-9])",
            _surface_norm(inv[-1].choice)) \
            and inv[-1].confidence >= 0.8 \
            and not _negated_about(inv[-1].choice,
                                   ["gateway", "timeout"]) else []
        candidate = root
        # A shared retraction recorded after the root-cause decision
        # supersedes it; approving anyway fabricated a status post
        # for a cause the team had already withdrawn (probe). But a
        # positive reaffirmation newer than the retraction restores
        # the pattern for intake/investigator, while approver kept
        # vetoing forever on the stale retraction (probe: intake
        # known-pattern again, approver still not approved).
        retract = _shared_retractions(store)
        if root and retract:
            latest = max(m.created_at for m in retract)
            if latest >= root[0].created_at and not any(
                    m.created_at > latest
                    for m in store.shared_memories()
                    if _all_terms(m.text + " ; " + " ".join(m.tags),
                                  ["checkout", "5xx"])
                    and not _negated_about(
                        m.text + " ; " + " ".join(m.tags),
                        ["checkout", "5xx", "gateway"])):
                root = []
        # Evidence must contain the basis of the decision: citing
        # only the last 20 prior decisions approved on a root cause
        # buried under 25 later notes without citing it (probe).
        # Candidate root line first, then the latest others, cap 20.
        if candidate:
            others = [d for d in prior if d.id != candidate[0].id][-19:]
            cited = candidate + others
        else:
            cited = prior[-20:]
        evidence = _unique_evidence(
            [_fit(f"{d.agent}: {d.choice}") for d in cited]) or \
            ["no prior decisions in shared context"]
        if not root:
            d = Decision(
                agent=self.name,
                question="Approve timeout change 2s -> 8s + retry cap?",
                choice="not approved: no investigator root-cause "
                       "decision in shared context",
                evidence=evidence,
                rejected=[{"option": "approve without root cause",
                           "reason": "no investigator decision to approve"}],
                confidence=0.4,
            )
            store.record_decision(d)
            return d
        d = Decision(
            agent=self.name,
            question="Approve timeout change 2s -> 8s + retry cap?",
            choice="approved, with status-page post per escalation policy",
            evidence=evidence,
            rejected=[{"option": "approve silently",
                       "reason": "outage >30min requires status post"}],
            confidence=0.95,
        )
        store.record_decision(d)
        post = Artifact(
            name="status-post.md",
            content="Checkout is degraded; a fix is being applied. "
                    "Next update in 30 minutes.",
            produced_by=self.name)
        # Re-approval must not stack identical status posts under one
        # name with different ids (ambiguous audit export, probe).
        # Case/separator variants of the same post name
        # ("Status-Post.md") stacked a second identical status
        # post under a lookalike name (probe); compare on the
        # surface norm readers see, not raw spelling.
        if not any(_surface_norm(a.name) == _surface_norm(post.name)
                   and _surface_norm(a.content)
                   == _surface_norm(post.content)
                   for a in store.artifacts()):
            store.add_artifact(post)
        return d


class SecondShiftAgent:
    """The payoff agent: starts cold, reads only shared context, and
    answers 'what happened and why?' without re-asking anyone."""
    name = "second-shift"

    def brief(self, store: MemoryStore) -> str:
        # Bounded reload (probe): the brief replayed EVERY decision
        # (with up to 100 rejected lines each) and EVERY shared
        # memory at full field length -- 2,000 notes made a 578k-char
        # brief, defeating the context-saving claim it exists to
        # prove. Show the latest 20 of each with per-field caps and
        # exact omitted counts; the full trace stays in the store /
        # audit export. Counts stay exact, never silently truncated.
        decisions = store.decisions()
        lines = ["Shift handoff brief (from shared context only):",
                 f"Decisions recorded: {len(decisions)}"
                 + (f" (showing latest 20, {len(decisions) - 20} "
                    f"earlier omitted; full trace in audit export)"
                    if len(decisions) > 20 else "")]
        for d in decisions[-20:]:
            lines.append(f"- [{_fit(_one_line(d.agent), 100)}] "
                         f"{_fit(_one_line(d.question), 200)} -> "
                         f"{_fit(_one_line(d.choice), 200)} "
                         f"(confidence {d.confidence:.2f})")
            for r in d.rejected[:3]:
                lines.append(
                    f"    rejected: {_fit(_one_line(r['option']), 100)}"
                    f" -- {_fit(_one_line(r['reason']), 100)}")
            if len(d.rejected) > 3:
                lines.append(f"    rejected: ... and "
                             f"{len(d.rejected) - 3} more omitted")
        # All shared memories counted, not only checkout ones: the
        # brief claimed "shared context" but reported 0 when the
        # only shared memory was a refund precedent (probe). Latest
        # 20 by created_at (id tie-break), exact total above them.
        shared = sorted(store.shared_memories(),
                        key=lambda m: (m.created_at, m.id))
        lines.append(f"Shared memories available to next shift: "
                     f"{len(shared)}"
                     + (f" (showing latest 20, {len(shared) - 20} "
                        f"earlier omitted)" if len(shared) > 20 else ""))
        for m in shared[-20:]:
            lines.append(f"- memory: {_fit(_one_line(m.text), 200)}")
        return "\n".join(lines)
