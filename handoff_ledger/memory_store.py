"""Context-layer abstraction.

LocalMemoryStore runs the whole demo offline at $0 cost and is what the
tests exercise. MekoMemoryStore is the production adapter: it is wired
for configuration (env vars) but deliberately does NOT call any endpoint
yet -- the Meko account / API key / datapack must be created first
(external approval item, see ../../ISSUES.md P0-2), and the exact calls
must be verified against the live account before being written here.
Guessing endpoints would produce a demo that breaks on stage.
"""
from __future__ import annotations

import copy
import math
import os
import re
import time
import unicodedata
from typing import Protocol

from .models import Artifact, Decision, KnowledgeDoc, MemoryItem


class MemoryStore(Protocol):
    def add_memory(self, item: MemoryItem) -> str: ...
    def search_memories(self, query_terms: list[str], shared_only: bool = False,
                        requester: str | None = None) -> list[MemoryItem]: ...
    def promote_memory(self, memory_id: str) -> None: ...
    def add_knowledge(self, doc: KnowledgeDoc) -> str: ...
    def search_knowledge(self, query_terms: list[str]) -> list[KnowledgeDoc]: ...
    def add_artifact(self, artifact: Artifact) -> str: ...
    def record_decision(self, decision: Decision) -> str: ...
    def decisions(self) -> list[Decision]: ...
    def artifacts(self) -> list[Artifact]: ...
    def shared_memories(self) -> list[MemoryItem]: ...


def _validate_query_terms(terms) -> list[str]:
    # A bare string iterates char-by-char and silently matches nothing
    # (same failure class as bare-string tags/evidence, fixed at write
    # time); refuse it at read time instead of returning empty recall.
    # Unbounded term lists made recall quadratic-feeling (probe:
    # 200k terms, ~4s on a one-memory store); cap count/length at
    # the same boundary style as every other field. Agents use <=3.
    if type(terms) not in (list, tuple) or len(terms) > 1000 or not all(
            type(t) is str and _encodable(t) and len(t) <= _MAX_CONTENT
            for t in terms):
        raise ValueError("query_terms must be a list of strings")
    return list(terms)


def _encodable(value: str) -> bool:
    # Lone surrogates store fine and only crash UTF-8 export later
    # (artifact sha256, Decision JSON file, audit page print).
    try:
        value.encode("utf-8")
        return True
    except UnicodeEncodeError:
        return False


# Printable-but-invisible fillers (Hangul/Khmer/Mongolian/braille blank):
# isprintable() passes them, so "alice\u115f" split one identity in two
# and a text of only fillers rendered as an empty audit bullet.
_INVISIBLE_FILLERS = set("\u115f\u1160\u17b4\u17b5"
                         "\u180b\u180c\u180d\u180f\u2800\U00016fe4"
                         # Hangul/halfwidth fillers are Lo, so category
                         # checks missed them: "approve\u3164" passed as a
                         # different option from rejected "approve".
                         "\u3164\uffa0")


def _is_invisible_char(c: str) -> bool:
    # Default-ignorable Mn (variation selectors, combining grapheme
    # joiner, Mongolian FVS, Khitan filler) and unassigned Cn render
    # as nothing/tofu: "approve\ufe0f" displayed as the rejected
    # "approve" yet passed coherence, and "check\ufe0fout" did not
    # recall as "checkout" (probe). Strip them wherever Cc/Cf/Co go.
    return (c in _INVISIBLE_FILLERS or c == "\u034f"
            or "\ufe00" <= c <= "\ufe0f"
            or "\U000e0100" <= c <= "\U000e01ef"
            # Musical begin/end format Mn (default-ignorable past Cf).
            or "\U0001d173" <= c <= "\U0001d182"
            or unicodedata.category(c) in ("Cc", "Cf", "Co", "Cn", "Me"))  # Me: enclosing keycap/circle renders boxed variant of same text


_ANSI_RE = re.compile(
    r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")


def _strip_invisible(value: str) -> str:
    # ANSI CSI/OSC sequences first: stripping only the ESC left the
    # "[31m" residue visible in brief/audit and "non-blank" at write.
    value = _ANSI_RE.sub("", value)
    # Private-use (Co) has no assigned glyph: it renders as tofu/blank
    # and a Co-only text passed as "non-blank" audit content (probe).
    return "".join(c for c in value if not _is_invisible_char(c))


def _has_visible(value: str) -> bool:
    # strip() alone leaves zero-width/filler-only strings "non-blank";
    # they store fine and render as nothing in brief/audit. A string of
    # combining marks alone (no base character) is the same: it renders
    # as a dotted circle, not content. Require a real base character.
    return any(unicodedata.category(c)[0] in "LNPS"
               for c in _strip_invisible(value))


# Visually identical Cyrillic/Greek/Armenian letters NFKC does not
# fold (probe 2027-01-01 20:31). Folding only collapses texts that
# read identically to a human; different words/numbers stay distinct.
_HOMOGLYPH_FOLD = str.maketrans({
    # Cyrillic lower: а е о р с у х і ј ѕ һ ԁ ԝ
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
    "\u0441": "c", "\u0443": "y", "\u0445": "x", "\u0456": "i",
    "\u0458": "j", "\u0455": "s", "\u04bb": "h", "\u0501": "d",
    "\u051d": "w",
    # Cyrillic upper: А В Е К М Н О Р С Т Х І Ј Ѕ Һ Ԁ Ԝ
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K",
    "\u041c": "M", "\u041d": "H", "\u041e": "O", "\u0420": "P",
    "\u0421": "C", "\u0422": "T", "\u0425": "X", "\u0406": "I",
    "\u0408": "J", "\u0405": "S", "\u04ba": "H", "\u0500": "D",
    "\u051c": "W",
    # Greek lower: α ε ι κ ν ο ρ τ υ χ ω ϲ
    "\u03b1": "a", "\u03b5": "e", "\u03b9": "i", "\u03ba": "k",
    "\u03bd": "v", "\u03bf": "o", "\u03c1": "p", "\u03c4": "t",
    "\u03c5": "u", "\u03c7": "x", "\u03c9": "w", "\u03f2": "c",
    # Greek upper: Α Β Ε Ζ Η Ι Κ Μ Ν Ο Ρ Τ Χ Υ
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z",
    "\u0397": "H", "\u0399": "I", "\u039a": "K", "\u039c": "M",
    "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T",
    "\u03a7": "X", "\u03a5": "Y",
    # Armenian օ, Latin ɑ/ɡ
    "\u0585": "o", "\u0251": "a", "\u0261": "g",
    # Probe 2027-01-01 21:34: florin/dotless-i and small-capital
    # letters scenarios._normalize already folds (ƒraud/deʟete/
    # admın) were missing here, so recall missed and the
    # ƒraud/fraud choice pair passed coherence.
    "\u0192": "f", "\u0131": "i",
    "\u1d00": "a", "\u0299": "b", "\u1d04": "c", "\u1d05": "d",
    "\u1d07": "e", "\ua730": "f", "\u0262": "g", "\u029c": "h",
    "\u026a": "i", "\u1d0a": "j", "\u1d0b": "k", "\u029f": "l",
    "\u1d0d": "m", "\u0274": "n", "\u1d0f": "o", "\u1d18": "p",
    "\u0280": "r", "\ua731": "s", "\u1d1b": "t", "\u1d1c": "u",
    "\u1d20": "v", "\u1d21": "w", "\u028f": "y", "\u1d22": "z",
})

def _fold_diacritics(value: str) -> str:
    # "cafe" and "café" are the same word to a reader (scenarios
    # already folds this way for exclusion matching), yet recall
    # found nothing for the unaccented query and choice/rejected
    # coherence passed the accented/unaccented pair (probe
    # 2027-01-01 20:02). NFKD-split and drop combining marks in
    # the diacritic blocks only -- Indic vowel signs etc. are
    # spelling, not decoration -- then NFC-recompose so Hangul
    # jamo and surviving mark sequences recompose. Identity keys
    # do NOT fold: "café" stays a distinct owner spelling there.
    # Non-decomposing letters fold by transliteration too
    # (probe 2027-01-01 20:06): "oeuvre" recalled no "œuvre"
    # memory and the œ/oe choice/rejected pair passed.
    # Lookalike letters fold too (probe 2027-01-01 20:31):
    # Cyrillic/Greek homoglyphs ("sc\u043ere", "check\u043eut")
    # read as the Latin word yet recalled nothing and passed
    # choice/rejected coherence. Identity keys do NOT fold, so a
    # Cyrillic owner spelling stays a distinct identity there
    # (and lookalike-only identities are refused at write time).
    value = value.translate(_HOMOGLYPH_FOLD)
    value = value.translate(str.maketrans({
    "\u00e6": "ae", "\u00c6": "AE", "\u0153": "oe",
    "\u0152": "OE", "\u00f8": "o", "\u00d8": "O",
    "\u0111": "d", "\u0110": "D", "\u00f0": "d",
    "\u00d0": "D", "\u00fe": "th", "\u00de": "TH",
    "\u0142": "l", "\u0141": "L", "\u0127": "h",
    "\u0126": "H", "\u014b": "n", "\u014a": "N",
    "\u0167": "t", "\u0166": "T",
}))
    return unicodedata.normalize("NFC", "".join(
        c for c in unicodedata.normalize("NFKD", value)
        if not (0x0300 <= ord(c) <= 0x036F
                or 0x1AB0 <= ord(c) <= 0x1AFF
                or 0x1DC0 <= ord(c) <= 0x1DFF
                or 0x20D0 <= ord(c) <= 0x20FF
                or 0xFE20 <= ord(c) <= 0xFE2F)))


def _norm_text(value: str) -> str:
    # Coherence/dedup/recall norm: invisible chars and whitespace runs
    # must not make "approve  now" / "approve\u200bnow" a different
    # option from "approve now" (brief renders them near-identically).
    # NFKC: fullwidth text ("ｃｈｅｃｋｏｕｔ ５ｘｘ") reads as
    # checkout 5xx but never recalled under NFC (probe); fold
    # compatibility forms in the coherence/recall norm only --
    # identity keys stay NFC and identity fields refuse them.
    return " ".join(_fold_diacritics(_strip_invisible(
        unicodedata.normalize("NFKC", value))).casefold().split())


def _identity_key(value: str) -> str:
    # "Alice"/"alice" and composed/decomposed "cafe\u0301" are one
    # identity, not two: owner-scoping, duplicate-id and citation
    # checks must compare canonical keys, not raw spellings.
    return unicodedata.normalize("NFC", value).casefold()


# Field caps: a 1M-char memory with 10k tags stored cleanly and a
# huge-evidence decision took ~25s in dedup norm before refusing
# (probe). Caps match the ticket cap (10k) for content and keep
# identity/tag fields address-sized; counts are capped separately
# at each write boundary below.
_MAX_CONTENT = 10000
_MAX_IDENTITY = 128


# Script names that can prefix a combining mark's Unicode name
# ("DEVANAGARI VOWEL SIGN AA", "HEBREW POINT SHEVA", "COMBINING
# CYRILLIC DASIA PNEUMATA"). A mark of another script glued to a
# Latin base ("alice\u093e", "alice\u05b0", "alice\u0610",
# "alice\u0485") renders a stray accent/sign and mints a second
# identity beside "alice" (probe, both pieces); a same-script mark
# in a pure-script name is ordinary spelling and stays. The first
# enumerated script list missed Hangul/Kana/Bamum/Syloti/Saurashtra/
# Kayah/Rejang/Tai Viet/Meetei marks, so the table now covers every
# script name word a combining mark can carry (probe, both pieces).
_MARK_SCRIPTS = frozenset(
    "ADLAM AHOM ARABIC ARMENIAN BALINESE BAMUM BASSA BATAK BENGALI "
    "BHAIKSUKI BRAHMI BUGINESE BUHID CHAKMA CHAM CANADIAN CHEROKEE "
    "COPTIC CYRILLIC DESERET DEVANAGARI DIVES DOGRA DUPLOYAN "
    "EGYPTIAN ETHIOPIC GEORGIAN GLAGOLITIC GRANTHA GREEK GUJARATI "
    "GUNJALA GURMUKHI HANGUL HANIFI HANUNOO HEBREW IDEOGRAPHIC "
    "JAVANESE KAITHI KANNADA KATAKANA-HIRAGANA KAWI KAYAH KHAROSHTHI "
    "KHITAN KHMER KHOJKI KHUDAWADI LAO LATIN LEPCHA LIMBU LISU "
    "MAHAJANI MAKASAR MALAYALAM MANDAIC MANICHAEAN MARCHEN MASARAM "
    "MEETEI MENDE MIAO MODI MONGOLIAN MYANMAR NAG NANDINAGARI NEWA "
    "NKO NYIAKENG OL OLD ORIYA OSAGE PAHAWH REJANG RUNIC SAMARITAN "
    "SAURASHTRA SHARADA SIDDHAM SINHALA SOGDIAN SOYOMBO SUNDANESE "
    "TAGBANWA VIETNAMESE BINDU CANDRABINDU KAVYKA "
    "SYLOTI SYRIAC TAGALOG TAI TAKRI TAMIL TELUGU THAANA THAI "
    "TIBETAN TIFINAGH TIRHUTA TOTO VEDIC WANCHO YEZIDI "
    "ZANABAZAR".split())
# Marks whose script word differs from their letters' name word.
_MARK_SCRIPT_ALIASES = {
    "KATAKANA-HIRAGANA": {"HIRAGANA", "KATAKANA"},
    "VEDIC": {"DEVANAGARI"},
    "IDEOGRAPHIC": {"CJK"},
    # Vietnamese alternate-reading marks annotate CJK ideographs;
    # bindu/candrabindu are Indic nasalization marks and kavyka a
    # Cyrillic mark: beside Latin letters each minted a second
    # identity past the script table, which never listed them
    # (probe, both pieces). Same-script spelling stays allowed.
    "VIETNAMESE": {"CJK"},
    "BINDU": {"DEVANAGARI", "GRANTHA", "BENGALI", "GUJARATI",
              "GURMUKHI", "KANNADA", "MALAYALAM", "ORIYA", "TAMIL",
              "TELUGU", "SINHALA"},
    "CANDRABINDU": {"DEVANAGARI", "GRANTHA", "BENGALI", "GUJARATI",
                    "GURMUKHI", "KANNADA", "MALAYALAM", "ORIYA",
                    "TAMIL", "TELUGU", "SINHALA"},
    "KAVYKA": {"CYRILLIC"},
}
# Symbol combining marks (bridge/not-tilde/homthetic/arrow/asterisk/
# zigzag/ligature-half/conjoining/musical/suspension/tie-double):
# they render punctuation/symbols over a base letter, never part of
# a name spelling -- "alice\u0346"/"alice\u0361"/"alice\ufe20"/
# "alice\U0001d165" minted second identities past the script check
# because their name word is no script at all (probe, both pieces).
# Ordinary diacritics (acute/grave/caron/cedilla/ring/tilde/hook/
# horn/ogonek, double acute/grave) stay allowed.
_SYMBOL_MARK_WORDS = frozenset(
    "ALMOST ANNUITY ANTICLOCKWISE ASTERISK BRIDGE CLOCKWISE "
    "CONJOINING DELETION DOTTED DOUBLED FERMATA FOUR HOMOTHETIC "
    "INFINITY IS LEFT LEFTWARDS LIGATURE MINUS MUSICAL NOT NUMBER "
    "PARENTHESES PHAISTOS PLUS REVERSE REVERSED RIGHT RIGHTWARDS "
    "SEAGULL SIGNWRITING SNAKE SQUARE SUSPENSION THREE TRIPLE "
    "TURNED UP UPWARDS DOWN DOWNWARDS VERTICAL WIGGLY X X-X "
    "ZIGZAG ZNAMENNY".split())


def _cross_script_mark(value: str) -> bool:
    letter_scripts = set()
    for c in value:
        if c.isalpha():
            name = unicodedata.name(c, "")
            if name:
                letter_scripts.add(name.split(" ", 1)[0])
    for c in value:
        if not unicodedata.category(c).startswith("M"):
            continue
        name = unicodedata.name(c, "")
        # Combining letters ("alice\u0363" renders alice+a) are
        # extra letters, not diacritics, in any script.
        if " LETTER " in name:
            return True
        words = name.split(" ")
        cand = words[1] if words[0] == "COMBINING" and len(words) > 1 \
            else words[0]
        if cand in _SYMBOL_MARK_WORDS:
            return True
        # Tie/double marks span two letters ("alice\u0361" renders
        # an arc); only double acute/grave are name diacritics.
        if cand == "DOUBLE" and not (
                len(words) > 2 and words[2] in ("ACUTE", "GRAVE")):
            return True
        # Dot-above-right is a symbol placement, not the i-dot.
        if name.endswith("DOT ABOVE RIGHT"):
            return True
        # Phonetic/notation marks whose name word is no script:
        # centralization stroke, open mark, inverted bridge/arch,
        # palatalized/retroflex hook, diaeresis-ring, dot-left,
        # half macron/tilde and medieval ur/us abbreviation marks
        # rendered symbols over "alice" as second identities
        # (probe, both pieces). Tone/diacritic combos stay.
        if any(k in name for k in (
                "CENTRALIZATION", "OPEN MARK", "INVERTED BRIDGE",
                "INVERTED DOUBLE ARCH", "PALATALIZED HOOK",
                "RETROFLEX HOOK", "DIAERESIS-RING", "DOT ABOVE LEFT",
                "DOT BELOW LEFT", " LEFT HALF", " RIGHT HALF")) \
                or cand in ("UR", "US"):
            return True
        if cand in _MARK_SCRIPTS:
            allowed = _MARK_SCRIPT_ALIASES.get(cand, {cand})
            if not allowed & letter_scripts:
                return True
    return False


def _require_str(value, field_name: str, identity: bool = False) -> None:
    # Identity/content fields must be real strings: an int id is stored
    # under a key promote_memory("123")/memory_ids_used can never cite,
    # and an int body/content crashes later (.strip/.encode) instead of
    # being refused at write time.
    if type(value) is not str or not _has_visible(value) \
            or not _encodable(value):
        raise ValueError(f"{field_name} must be a non-blank string")
    if len(value) > (_MAX_IDENTITY if identity else _MAX_CONTENT):
        raise ValueError(f"{field_name} exceeds maximum length")
    # Padded identity (" m1 " vs "m1") is a second, uncitable identity.
    if identity and value != value.strip():
        raise ValueError(f"{field_name} must not have surrounding whitespace")
    # "alice  smith" (double space) is a second owner identity next to
    # "alice smith"; identity whitespace must already be canonical.
    if identity and value != " ".join(value.split()):
        raise ValueError(f"{field_name} must use single spaces")
    # A token that is only a combining mark ("alice \u0301", leading
    # "\u0301alice") is a second identity rendering as a stray accent.
    if identity and any(unicodedata.category(tok[0]).startswith("M")
                        for tok in value.split()):
        raise ValueError(f"{field_name} must not start a token with a mark")
    # Zero-width/control variants ("alice\u200b") split one agent into
    # two owner-scoping identities, same class as padded identity.
    if identity and any(not c.isprintable() or _is_invisible_char(c)
                        or c in "\ufffc\ufffd"
                        or "\U0001f3fb" <= c <= "\U0001f3ff"
                        for c in value):
        # Variation selectors / combining grapheme joiner are printable
        # Mn, so the isprintable check alone let "alice\ufe0f" split
        # one owner into two identities.
        raise ValueError(f"{field_name} must not contain invisible characters")
    if identity:
        # Compatibility forms (fullwidth) that NFKC would rewrite are
        # refused, not silently merged (same rule as SealedCap bidder).
        if unicodedata.normalize("NFKC", value) != \
                unicodedata.normalize("NFC", value):
            raise ValueError(
                f"{field_name} must not use compatibility characters")
        # Letter-lookalike families the SealedCap bidder check
        # already refuses were never ported here: small-capital
        # "\u1d00lice", IPA "\u0251lice"/"\u0259lice", letterlike/
        # enclosed/regional/squared symbols ("alice\U0001f170",
        # "alice\U0001f1e6", "alice\u212e"), typographic
        # punctuation ("alice\u2010bob" beside "alice-bob") and
        # zalgo-stacked marks each minted a second owner identity
        # beside "alice", splitting owner-scoping (probe).
        if any("SMALL CAPITAL" in unicodedata.name(c, "")
               or (unicodedata.name(c, "").startswith("LATIN")
                   and any(k in unicodedata.name(c, "") for k in
                           ("SCHWA", "TURNED", "ESH", "EZH", "IOTA",
                            "ALPHA", "GAMMA", "PHI", "TONE",
                            "REVERSED", "CLICK", "TRILL",
                            "SINOLOGICAL")))
               # Reversed/click/trill Latin letters, the
               # sinological dot (renders a middle dot),
               # two-with-stroke and the reversed roman numeral
               # (renders C) minted second owners beside "alice"
               # as glyph lookalikes (probe, both pieces).
               or c in "\u01bb\u2183\u2184"
               # Non-ASCII punctuation generically (guillemets, CJK
               # brackets/comma, Arabic marks, bullets: category P*)
               # minted second identities past the enumerated
               # typographic set (probe); identity punctuation is
               # ASCII. fraction/division slashes are Sm, stay enumerated.
               or c in "\u2212\u2044\u2215\u29f5\u29f8"
               or (not c.isascii()
                   and unicodedata.category(c).startswith("P"))
               or c in "\u2104\u2108\u2114\u2117\u2118\u211e\u211f"
                       "\u2123\u2125\u2127\u2129\u212e\u213a"
                       "\u218a\u218b\u2132\u2141\u2142\u2143\u2144\u214a\u214b"
                       "\u214c\u214d\u214e\u214f"
               or "\U0001f1e6" <= c <= "\U0001f1ff"
               or "\U0001f18b" <= c <= "\U0001f1ac"
               or "\U0001f10b" <= c <= "\U0001f10c"
               or (unicodedata.category(c) == "So"
                   and "LATIN" in unicodedata.name(c, "")
                   and "LETTER" in unicodedata.name(c, ""))
               # APL alpha symbols (So, render as alpha) and Sk
               # modifier symbols (tone marks, modifier colon/
               # equals/tack) minted a second owner identity
               # beside "alice" (probe, same family as bidder).
               or c in "\u2376\u237a"
               or unicodedata.category(c) == "Sk"
               # Click/glottal letters render as punctuation
               # ("alice\u01c0bob" beside "alice|bob",
               # "alice\u01c3" beside "alice!", "alice\u0294bob"
               # beside "alice?bob") yet category Lo/Ll slipped
               # every punctuation check (probe, both pieces).
               or c in "\u01c0\u01c1\u01c2\u01c3\u0294\u0295\u0296"
               # Combining overlay/comma/vertical-line/equals/
               # low-line marks (Mn) render punctuation over a
               # base letter: "o\u0313brien" beside "o'brien",
               # struck/barred "alice" -- second owner identities
               # past the Me/VS checks (probe, both pieces).
               or c in "\u030d\u030e\u0312\u0313\u0314\u0315"
                       "\u0332\u0333\u0347"
               or "\u20d0" <= c <= "\u20f0"
               or "OVERLAY" in unicodedata.name(c, "")
               # Exempt-script components (Hangul jamo, ideographic
               # description, CJK strokes/radicals) minted second
               # owners beside "alice" (probe, both pieces); real
               # Hangul/CJK syllable/ideograph names stay allowed.
               or "\u1100" <= c <= "\u11ff"
               or "\ua960" <= c <= "\ua97f"
               or "\ud7b0" <= c <= "\ud7fb"
               or "\u2e80" <= c <= "\u2fff"
               or "\u31c0" <= c <= "\u31ef"
               # Phonetic transcription letters past the enumerated
               # schwa/esh/turned keywords: IPA Extensions remainder
               # (open e/o, script g, i-stroke, u-bar, upsilon,
               # click/percussive/digraph letters) and Phonetic
               # Extensions/Supplement (sideways/half o, middle-tilde
               # and palatal/retroflex-hook letters) minted second
               # owners beside "alice" (probe, both pieces).
               # Transcription glyphs are not identity spelling;
               # ordinary accented letters and eng (U+014B, outside
               # these blocks) stay allowed.
               or "\u0250" <= c <= "\u02af"
               or "\u1d00" <= c <= "\u1dbf"
               # Digraph/abbreviation/insular/blackletter/script
               # glyphs render two letters or a whole syllable in
               # one codepoint ("alice\ua732" beside "aliceaa",
               # "alice\ua76a" et-abbreviation, insular r beside
               # r): second owners past every keyword above, and
               # the SealedCap bidder allocated them too (probe,
               # both pieces). Ordinary ligatures in living
               # orthography (ae/oe/thorn) stay allowed.
               or (unicodedata.name(c, "").startswith("LATIN")
                   and any(k in unicodedata.name(c, "") for k in
                           ("DIGRAPH", "INSULAR", "BLACKLETTER",
                            "SCRIPT", "EGYPTOLOGICAL", "SALTILLO",
                            "TRESILLO", "HENG", "GLOTTAL",
                            "VOLAPUK", "VISIGOTHIC", "VEND",
                            "YOGH", "HWAIR", "WYNN", "ANGLICANA",
                            "SIGMOID", "ROTUNDA", "FLOURISH",
                            "SQUIRREL", "MIDDLE SCOTS",
                            # Archaic/medieval Latin glyphs past
                            # the digraph list: omega/lambda,
                            # topbar, middle-Welsh ll/v, double
                            # thorn/r, barred e, swash/crossed
                            # tails, fishhook/belt/mid-height and
                            # palatal/retroflex hooks, long/short
                            # right leg, hook tail, oblique stroke
                            # and long-s-with-stroke render as
                            # ordinary letters/abbreviations and
                            # minted second identities (probe,
                            # both pieces). Living hook/stroke
                            # orthographies (Hausa, Ewe, Maltese,
                            # Vietnamese) stay allowed.
                            "MIDDLE-WELSH", "DOUBLE THORN",
                            "DOUBLE R", "OMEGA", "LAMBDA",
                            "TOPBAR", "BARRED", "SWASH",
                            "CROSSED-TAIL", "FISHHOOK", "BELT",
                            "MID-HEIGHT", "PALATAL HOOK",
                            "RETROFLEX HOOK", "LONG RIGHT LEG",
                            "SHORT RIGHT LEG", "HOOK TAIL",
                            "OBLIQUE STROKE", "LONG S WITH",
                            # Descender/bar/curl/half/notch and
                            # Greek-name/old-orthography Latin
                            # glyphs past the archaic list:
                            # descender h/k/z/n, double-bar and
                            # bar l/c, diagonal-stroke t, half h,
                            # notch e, low-ring o, curl d/l/n/t/v/s,
                            # Latin chi/beta, old Polish o, lenis f,
                            # lazy-s/middle-tilde/ring l, inverted
                            # oe, stirrup/handle-less r, left-hook
                            # u, long-left-leg x, Sakha yat and
                            # iotified e minted second identities
                            # (probe, both pieces). Living hook/
                            # stroke orthographies stay allowed.
                            "DESCENDER", "DOUBLE BAR", "WITH BAR",
                            "DIAGONAL STROKE", "HALF H", "NOTCH",
                            "LOW RING", "WITH CURL", "CHI", "BETA",
                            "OLD POLISH", "LENIS", "LAZY",
                            "MIDDLE TILDE", "MIDDLE RING",
                            "INVERTED OE", "STIRRUP",
                            "WITHOUT HANDLE", "LEFT HOOK",
                            "LONG LEFT LEG", "SAKHA", "IOTIFIED",
                            "STRETCHED",
                            # Kra/delta/y-loop/right-hook/
                            # low-right-ring archaic glyphs
                            # past the descender list minted
                            # second identities (probe, both
                            # pieces). Dotless i/j and ordinary
                            # hook letters stay allowed.
                            "KRA", "DELTA", "WITH LOOP",
                            "RIGHT HOOK", "LOW RIGHT RING")))
               or c in "\u0180\u023a\u023b\u023c\u023e\u0243\u0246\u0247"
                       "\u0248\u0249\u024c\u024d\u024e\u024f\u2c65"
                       "\ua798\ua799\ua7b8\ua7b9\uab3f\u2c72\u2c73"
               or c in "\u0195\u01a2\u01a3\u0222\u0223\u0238\u0239"
                       "\ua728\ua729\ua74e\ua74f\ua760\ua761"
                       "\uab50\uab62\uab63\uab66\uab67"
               or "\ua732" <= c <= "\ua73d"
               or "\ua76a" <= c <= "\ua778"
               or "\ua740" <= c <= "\ua767"
               # Casefold targets: capital phonetic letters
               # (open o/e, i-stroke, upsilon, hook capitals)
               # casefold INTO the IPA/phonetic blocks above, so
               # checking only the raw spelling let "alice\u0186"
               # in while "alice\u0254" was refused -- and the
               # identity key casefolds, minting exactly the
               # refused owner (probe; bidder already casefolds
               # before its check). Check both spellings.
               for c in value + value.casefold()):
            raise ValueError(
                f"{field_name} must not use letter lookalikes")
        # Spacing modifier letters (Lm: modifier apostrophe/prime/
        # turned comma/double apostrophe/raised exclamation) are
        # punctuation lookalikes: "o\u02bcbrien" minted a second
        # owner beside "o'brien" (probe; SealedCap bidder already
        # refuses them via generic script derivation, this check
        # only enumerated six scripts). Identity punctuation is
        # ASCII; pure-script Lm (kana iteration mark in a CJK
        # name, Arabic tatweel) has no Latin letter and stays.
        if any(unicodedata.category(c) == "Lm" for c in value) \
                and any(unicodedata.name(c, "").startswith("LATIN")
                        for c in value):
            raise ValueError(
                f"{field_name} must not use modifier-letter punctuation")
        # Non-ASCII numeric forms (Arabic-Indic digit, dingbat/
        # negative circled numbers, Ethiopic/Tamil digits,
        # ideographic zero: Nd/No/Nl) minted a second owner
        # identity beside "alice2" that NFKC does not fold
        # (probe; SealedCap bidder already refuses Nd).
        # Identity digits are ASCII; turned digits are So and
        # join the letterlike set above.
        if any(unicodedata.category(c) in ("Nd", "No", "Nl")
               and not c.isascii() for c in value):
            raise ValueError(
                f"{field_name} digits must be ASCII")
        run = 0
        for c in value:
            run = run + 1 if unicodedata.category(c).startswith("M") \
                else 0
            if run > 3:
                raise ValueError(
                    f"{field_name} has stacked combining marks")
        # Mixed Latin+Cyrillic/Greek is the classic homoglyph spoof
        # ("\u0430lice" renders as "alice" in the audit trail but is a
        # second identity); refuse it at write time.
        # The enumerated six-script list never matched the SealedCap
        # bidder generic derivation: Latin+Bengali/Devanagari/Thai/
        # Hebrew/Arabic/Runic identities ("alice\u0985" etc.) were
        # accepted as second owner identities (probe). Derive the
        # script from the Unicode name generically, same as bidder;
        # CJK/kana/Hangul beside Latin is an ordinary name spelling.
        scripts = set()
        for c in value:
            if c.isalpha():
                name = unicodedata.name(c, "")
                script = name.split(" ", 1)[0] if name else ""
                if script in ("CJK", "HIRAGANA", "KATAKANA", "HANGUL"):
                    continue
                scripts.add(script or "?")
        if len(scripts) > 1:
            raise ValueError(f"{field_name} must not mix lookalike scripts")
        if _cross_script_mark(value):
            raise ValueError(
                f"{field_name} must not use cross-script marks")
        # Pure-script lookalike: all-Cyrillic "\u0430\u0441\u0435" renders
        # as Latin "ace" with no Latin letter to trip the mixed check.
        # Refuse identities whose every letter is a Latin confusable;
        # real Cyrillic/Greek names contain non-confusable letters.
        # Extended to the SealedCap bidder set (both cases, this
        # check does not casefold): pure Runic/Cherokee/Armenian/
        # Coptic/Canadian lookalikes allocated here as owner
        # identities while the bidder check refused them (probe).
        confusable = set("\u0430\u0435\u043e\u0440\u0441\u0443\u0445"
                         "\u0455\u0456\u0458\u04bb\u0410\u0412\u0415"
                         "\u041a\u041c\u041d\u041e\u0420\u0421\u0422"
                         "\u0425\u03bf\u03c1\u03c7\u03c5\u0391\u0392"
                         "\u0395\u0396\u0397\u0399\u039a\u039c\u039d"
                         "\u039f\u03a1\u03a4\u03a7\u03b1\u03b5\u03b9"
                         "\u03ba\u03bd\u03c4\u03c9\u03b2\u0432\u043a"
                         "\u043c\u043d\u0442\u0454\u0404\u2c81\u2c89"
                         "\u2c9f\u2ca3\u2ca5\u2ca7\u2cad\u2c80\u2c88"
                         "\u2c9e\u2ca2\u2ca4\u2ca6\u2cac\u0561\u0585"
                         "\u0531\u0555\u13aa\u0131\u13a0\u13a1\u13a2"
                         "\u13a3\u13a4\u13a5\u13a6\u13a8\u13a9\u13ac"
                         "\u13ad\u13af\u13b3\u13b6\u13cd\u13d3\u13d4"
                         "\u13da\u1403\ua4ee\u16b1\u16b9\u16cf\u16c1"
                         "\u16ba\u16d7\u16d2\U00010428\U00010400"
                         "\U000104d8\U000104b0")
        alpha = [c for c in value if c.isalpha()]
        if alpha and all(c in confusable for c in alpha):
            raise ValueError(
                f"{field_name} must not be a lookalike-only identity")


def _require_record(value, cls, name: str) -> None:
    # A dict/None record crashed with bare AttributeError mid-write;
    # refuse wrong record types at the boundary like other bad input.
    # Exact type, not isinstance: a subclass property can present one
    # value at validation and another in the deepcopy (probe: private
    # memory stored shared=True while displaying shared=False, leaking
    # to anonymous search). Records are plain data at this boundary.
    if type(value) is not cls:
        raise ValueError(f"{name} must be a {cls.__name__}")


def _require_timestamp(value, field_name: str) -> None:
    # created_at orders the audit trail; a string/NaN/negative value
    # stores fine and only breaks replay/sorting later.
    # Exact type: an int/float subclass can override __lt__ and store
    # a negative timestamp past this check (probe: EvilInt(-5) stored).
    if type(value) not in (int, float) \
            or not math.isfinite(value) or value < 0:
        raise ValueError(f"{field_name} must be a finite non-negative number")
    # Future-dated records lock governance (probe): newest-word-wins
    # ordering means a root-cause decision dated +10y stays "latest"
    # past a real later abstention (approver still approved), and a
    # future positive memory defeats every later retraction (intake
    # stayed known-pattern). Allow only small clock skew.
    if value > time.time() + 300:
        raise ValueError(f"{field_name} must not be in the future")


def _score(text: str, terms: list[str]) -> int:
    # Canonical equivalence: decomposed "cafe\u0301" must recall the
    # composed "caf\u00e9" memory, same rule as identity keys.
    # Invisible-split text ("check\u200bout") must still recall as
    # "checkout": brief/audit strip those chars, so display and recall
    # must agree. Whitespace runs collapse on both sides too.
    low = _norm_text(text)
    # Empty/blank terms are substrings of everything; they must not match.
    # Repeated terms must not inflate rank: score distinct terms only.
    distinct = {n for t in terms if (n := _norm_text(t))}
    return sum(1 for t in distinct if t in low)


class LocalMemoryStore:
    """In-process stand-in with the same semantics we need from Meko:
    private vs shared memories, keyword recall, append-only traces."""

    def __init__(self) -> None:
        self._memories: dict[str, MemoryItem] = {}
        self._knowledge: dict[str, KnowledgeDoc] = {}
        self._artifacts: dict[str, Artifact] = {}
        self._decisions: list[Decision] = []
        # Canonical-key indexes: duplicate/citation checks used to
        # rebuild the full key set on every write (O(n^2) bulk load:
        # 5,000 memories took ~43s in bench.py). Same semantics,
        # maintained incrementally on each accepted write.
        self._memory_keys: dict[str, str] = {}
        self._knowledge_keys: dict[str, str] = {}
        self._artifact_keys: dict[str, str] = {}
        self._decision_keys: set[str] = set()

    def add_memory(self, item: MemoryItem) -> str:
        _require_record(item, MemoryItem, "memory")
        _require_timestamp(item.created_at, "memory created_at")
        # Append-only semantics: a duplicate id must not silently overwrite
        # an earlier memory (audit trail would lose the original).
        # shared must be a real bool: a truthy string like "false" would
        # silently publish a private memory, bypassing promote governance.
        if type(item.shared) is not bool:
            raise ValueError("memory shared must be a bool")
        if not type(item.text) is str or not _has_visible(item.text) \
                or not _encodable(item.text) \
                or len(item.text) > _MAX_CONTENT:
            raise ValueError("memory text must not be blank or oversized")
        # Provenance + identity: a blank id/source makes the trace
        # unreferenceable and owner-scoping meaningless; a bare-string
        # tags value joins char-by-char and silently breaks recall.
        _require_str(item.id, "memory id", identity=True)
        _require_str(item.source_agent, "memory source_agent", identity=True)
        if type(item.tags) not in (list, tuple) or len(item.tags) > 100 \
                or not all(
                type(t) is str and _has_visible(t) and _encodable(t)
                and len(t) <= _MAX_IDENTITY
                for t in item.tags):
            raise ValueError("memory tags must be a list of non-blank strings")
        if _identity_key(item.id) in self._memory_keys:
            raise ValueError(f"duplicate memory id: {item.id}")
        self._memories[item.id] = copy.deepcopy(item)
        self._memory_keys[_identity_key(item.id)] = item.id
        return item.id

    def search_memories(self, query_terms, shared_only=False, requester=None):
        query_terms = _validate_query_terms(query_terms)
        # Truthy "false" would silently hide even the owner's private
        # memory; requester identity must be a real name or None.
        if type(shared_only) is not bool:
            raise ValueError("shared_only must be a bool")
        if requester is not None:
            _require_str(requester, "requester", identity=True)
        # Private memory is owner-scoped: visible only to its source agent
        # until promoted. The default (no requester) must not leak another
        # agent's private notes -- promotion is the only way into shared.
        def visible(m):
            if m.shared:
                return True
            return not shared_only and requester is not None \
                and _identity_key(requester) == _identity_key(m.source_agent)
        # Score once per memory on the same text+tags surface used for
        # matching (a tag-only 2-term hit must outrank a 1-term text
        # hit); tie-break on canonical id so equal-score recall order
        # never depends on insertion order (demo/audit reproducibility).
        scored = []
        for m in self._memories.values():
            if visible(m):
                score = _score(m.text + " " + " ".join(m.tags), query_terms)
                if score > 0:
                    scored.append((score, m))
        ranked = [m for _, m in sorted(
            scored, key=lambda sm: (-sm[0], _identity_key(sm[1].id)))]
        # Copies: mutating a hit must not rewrite stored memory or flip
        # private -> shared, bypassing promote_memory.
        return copy.deepcopy(ranked)

    def promote_memory(self, memory_id: str) -> None:
        _require_str(memory_id, "memory id", identity=True)
        stored = self._memory_keys.get(_identity_key(memory_id))
        if stored is None:
            raise ValueError(f"unknown memory id: {memory_id}")
        self._memories[stored].shared = True

    def add_knowledge(self, doc: KnowledgeDoc) -> str:
        _require_record(doc, KnowledgeDoc, "knowledge")
        _require_str(doc.id, "knowledge id", identity=True)
        _require_str(doc.title, "knowledge title")
        _require_str(doc.body, "knowledge body")
        if _identity_key(doc.id) in self._knowledge_keys:
            raise ValueError(f"duplicate knowledge id: {doc.id}")
        self._knowledge[doc.id] = copy.deepcopy(doc)
        self._knowledge_keys[_identity_key(doc.id)] = doc.id
        return doc.id

    def search_knowledge(self, query_terms):
        query_terms = _validate_query_terms(query_terms)
        scored = [(score, d) for d in self._knowledge.values()
                  if (score := _score(d.title + " " + d.body,
                                      query_terms)) > 0]
        ranked = [d for _, d in sorted(
            scored, key=lambda sd: (-sd[0], _identity_key(sd[1].id)))]
        return copy.deepcopy(ranked)

    def add_artifact(self, artifact: Artifact) -> str:
        _require_record(artifact, Artifact, "artifact")
        for field_name in ("id", "name", "content", "produced_by"):
            _require_str(getattr(artifact, field_name),
                         f"artifact {field_name}",
                         identity=field_name in ("id", "produced_by"))
        if _identity_key(artifact.id) in self._artifact_keys:
            raise ValueError(f"duplicate artifact id: {artifact.id}")
        self._artifacts[artifact.id] = copy.deepcopy(artifact)
        self._artifact_keys[_identity_key(artifact.id)] = artifact.id
        return artifact.id

    def record_decision(self, decision: Decision) -> str:
        _require_record(decision, Decision, "decision")
        _require_timestamp(decision.created_at, "decision created_at")
        # Audit invariant: a trace with no evidence or no rejected option
        # cannot answer "why this, and what did you reject?" -- refuse it
        # at write time instead of letting the audit page show empty lists.
        for field_name in ("agent", "question", "choice"):
            _require_str(getattr(decision, field_name),
                         f"decision {field_name}",
                         identity=field_name == "agent")
        # A bare string is iterable char-by-char; it is not a list of
        # evidence items and would render as one bullet per character.
        if type(decision.evidence) not in (list, tuple) \
                or not decision.evidence or len(decision.evidence) > 100 \
                or not all(
                type(e) is str and _has_visible(e) and _encodable(e)
                and len(e) <= _MAX_CONTENT
                for e in decision.evidence):
            raise ValueError("decision evidence must be non-empty")
        # Extra keys are refused too: a non-serializable extra value
        # records fine and only crashes to_json()/audit export later.
        if type(decision.rejected) not in (list, tuple) \
                or not decision.rejected or len(decision.rejected) > 100 \
                or not all(
                type(r) is dict and set(r) == {"option", "reason"}
                and type(r.get("option")) is str
                and _has_visible(r["option"])
                and _encodable(r["option"])
                and len(r["option"]) <= _MAX_CONTENT
                and type(r.get("reason")) is str
                and _has_visible(r["reason"])
                and _encodable(r["reason"])
                and len(r["reason"]) <= _MAX_CONTENT
                for r in decision.rejected):
            raise ValueError(
                "decision rejected must list {option, reason} entries")
        # Coherence: the chosen option cannot also be a rejected one,
        # and duplicated evidence/options inflate the trace without
        # adding information -- both make the audit story self-contradict.
        norm = _norm_text
        if norm(decision.choice) in {norm(r["option"]) for r in decision.rejected}:
            raise ValueError("decision choice must not be a rejected option")
        if len({norm(e) for e in decision.evidence}) != len(decision.evidence):
            raise ValueError("decision evidence must not repeat entries")
        if len({norm(r["option"]) for r in decision.rejected}) != len(decision.rejected):
            raise ValueError("decision rejected options must not repeat")
        # Exact type: a float subclass overriding __le__/__ge__ stored
        # confidence=999 past the [0, 1] check (probe).
        if type(decision.confidence) not in (int, float) \
                or not 0.0 <= decision.confidence <= 1.0:
            raise ValueError("decision confidence must be within [0, 1]")
        _require_str(decision.id, "decision id", identity=True)
        # Referential integrity: a trace citing a memory that does not
        # exist cannot be replayed -- the core audit claim. A bare
        # string would iterate char-by-char as fake ids.
        by_key = self._memory_keys
        if type(decision.memory_ids_used) not in (list, tuple) \
                or len(decision.memory_ids_used) > 1000 \
                or not all(type(mid) is str
                           and _identity_key(mid) in by_key
                           for mid in decision.memory_ids_used):
            raise ValueError(
                "decision memory_ids_used must reference stored memories")
        # Store canonical stored ids so replay cites exactly one spelling.
        resolved_ids = [by_key[_identity_key(mid)]
                        for mid in decision.memory_ids_used]
        # Governance: a trace may only cite memories the deciding agent
        # could actually read -- shared, or its own private notes.
        # Citing another agent's unpromoted memory fabricates provenance.
        if any(not self._memories[mid].shared
               and _identity_key(self._memories[mid].source_agent)
               != _identity_key(decision.agent)
               for mid in resolved_ids):
            raise ValueError(
                "decision memory_ids_used cites inaccessible private memory")
        if len(set(resolved_ids)) != len(resolved_ids):
            raise ValueError("decision memory_ids_used must not repeat ids")
        if _identity_key(decision.id) in self._decision_keys:
            raise ValueError(f"duplicate decision id: {decision.id}")
        stored_decision = copy.deepcopy(decision)
        stored_decision.memory_ids_used = resolved_ids
        self._decisions.append(stored_decision)
        self._decision_keys.add(_identity_key(decision.id))
        return decision.id

    def decisions(self):
        # Copies: callers must not be able to rewrite recorded history by
        # mutating a returned Decision (append-only audit trail).
        # Stable chronological replay: out-of-order created_at must not
        # present the trace backwards; ties keep insertion order.
        return copy.deepcopy(sorted(self._decisions,
                                    key=lambda d: d.created_at))

    def shared_memories(self):
        # Every promoted memory, sorted by canonical id (deterministic
        # brief/export); copies so callers cannot unshare history.
        return copy.deepcopy(sorted(
            (m for m in self._memories.values() if m.shared),
            key=lambda m: _identity_key(m.id)))

    def artifacts(self):
        # Sorted by canonical id, like search tie-breaks: export order
        # must not depend on insertion order (audit reproducibility).
        return copy.deepcopy(sorted(
            self._artifacts.values(), key=lambda a: _identity_key(a.id)))


class MekoNotConfigured(RuntimeError):
    pass


class MekoMemoryStore:
    """Production adapter placeholder (see module docstring).

    Configuration contract, to be filled after account approval:
      MEKO_API_KEY      -- key for the Meko account (never commit it)
      MEKO_DATAPACK_ID  -- datapack holding this app's shared context
    Each method maps to one datapack primitive:
      add_memory/search_memories/promote_memory -> memory + shared memory
      add_knowledge/search_knowledge            -> knowledge base
      add_artifact                              -> artifacts
      record_decision/decisions                 -> decision traces
    """

    def __init__(self, transport=None, datapack_id=None, budget=None) -> None:
        # Injected transport (fake locally; live only after per-method
        # verification on the real account) owns its own auth, so no
        # credential is read here. Without a transport the env contract
        # below still applies and every method refuses to run -- the
        # adapter layer in meko_adapter.py is proven, the wire is not.
        self.datapack_id = datapack_id or os.environ.get(
            "MEKO_DATAPACK_ID", "")
        self._adapter = None
        if transport is not None:
            if not self.datapack_id:
                raise MekoNotConfigured(
                    "datapack_id required when a transport is injected")
            from .meko_adapter import MekoAdapterStore
            self._adapter = MekoAdapterStore(
                transport, self.datapack_id, budget=budget)
            return
        self._credential = os.environ.get("MEKO_API_KEY", "")
        if not self._credential or not self.datapack_id:
            raise MekoNotConfigured(
                "MEKO_API_KEY / MEKO_DATAPACK_ID not set; "
                "Meko account creation is a pending approval item.")

    @property
    def budget(self):
        return self._adapter.budget if self._adapter is not None else None

    def _todo(self, name: str):
        raise NotImplementedError(
            f"MekoMemoryStore.{name}: verify against live Meko account first")

    def add_memory(self, item):
        return self._adapter.add_memory(item) if self._adapter else self._todo("add_memory")
    def search_memories(self, q, shared_only=False, requester=None):
        return self._adapter.search_memories(q, shared_only, requester) if self._adapter else self._todo("search_memories")
    def promote_memory(self, mid):
        return self._adapter.promote_memory(mid) if self._adapter else self._todo("promote_memory")
    def add_knowledge(self, doc):
        return self._adapter.add_knowledge(doc) if self._adapter else self._todo("add_knowledge")
    def search_knowledge(self, q):
        return self._adapter.search_knowledge(q) if self._adapter else self._todo("search_knowledge")
    def add_artifact(self, a):
        return self._adapter.add_artifact(a) if self._adapter else self._todo("add_artifact")
    def record_decision(self, d):
        return self._adapter.record_decision(d) if self._adapter else self._todo("record_decision")
    def decisions(self):
        return self._adapter.decisions() if self._adapter else self._todo("decisions")
    def artifacts(self):
        return self._adapter.artifacts() if self._adapter else self._todo("artifacts")
    def shared_memories(self):
        return self._adapter.shared_memories() if self._adapter else self._todo("shared_memories")
