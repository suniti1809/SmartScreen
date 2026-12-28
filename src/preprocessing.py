"""Text cleaning, optional PII redaction, and skill extraction (regex + optional spaCy)."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable

from src.skills import ALIAS_TO_CANONICAL, get_skill_group

# Precompiled cleaning patterns
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{4,6}")
_HANDLE_RE = re.compile(r"@\w+")
_NON_ALNUM_RE = re.compile(r"[^a-zA-Z0-9+#./\-\s]")
_WHITESPACE_RE = re.compile(r"\s+")

# Common institution / university phrasing patterns for optional blind screening
_EDUCATION_ENTITY_RE = re.compile(
    r"(?:"
    r"\b(?:university|institute of technology|college of engineering|institute|college|school of)\s+"
    r"(?:of\s+)?[A-Za-z&.,\- ]{2,45}"
    r"|"
    r"\b[A-Za-z][A-Za-z&.\-]*(?:\s+[A-Za-z][A-Za-z&.\-]*){0,3}\s+"
    r"(?:university|institute of technology|college of engineering|engineering college|institute|college)\b"
    r")",
    re.IGNORECASE,
)
_KNOWN_COLLEGES_RE = re.compile(
    r"\b(?:mnnit|iit|nit|iiit|bits|dtu|nsut|vit|srm|mit|stanford|harvard|berkeley|cmu|"
    r"oxford|cambridge|amity|lpu|pict|coep)\b(?:\s+[A-Za-z]+){0,2}",
    re.IGNORECASE,
)
_EDUCATION_LINE_RE = re.compile(
    r"^(?:b\.?tech|m\.?tech|b\.?e\.?|m\.?e\.?|b\.?sc|m\.?sc|bca|mca|mba|ph\.?d)[^\n]*$",
    re.IGNORECASE | re.MULTILINE,
)
_COMMON_HONORIFIC_NAME_RE = re.compile(
    r"^(?:mr\.?|ms\.?|mrs\.?|dr\.?)?\s*[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2}\s*$",
    re.MULTILINE,
)

# Precompile skill regex patterns sorted longest-first to avoid partial overshadowing
_SKILL_PATTERNS: list[tuple[re.Pattern[str], str]] = []
for _alias in sorted(ALIAS_TO_CANONICAL.keys(), key=len, reverse=True):
    # Skip very short single-letter aliases that cause false positives in plain regex
    if len(_alias) == 1 and _alias in {"r", "c"}:
        _pattern = re.compile(rf"(?<![a-zA-Z0-9]){re.escape(_alias)}(?![a-zA-Z0-9])")
    else:
        _pattern = re.compile(
            rf"(?<![a-zA-Z0-9+#.]){re.escape(_alias)}(?![a-zA-Z0-9+#.])",
            re.IGNORECASE,
        )
    _SKILL_PATTERNS.append((_pattern, ALIAS_TO_CANONICAL[_alias]))


def _load_spacy_matcher():
    """Optionally initialize spaCy PhraseMatcher if spaCy is installed."""
    try:
        import spacy
        from spacy.matcher import PhraseMatcher

        try:
            nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer"])
        except Exception:
            nlp = spacy.blank("en")

        matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
        for canonical in sorted(set(ALIAS_TO_CANONICAL.values())):
            aliases = [a for a, c in ALIAS_TO_CANONICAL.items() if c == canonical]
            patterns = [nlp.make_doc(alias) for alias in aliases]
            matcher.add(canonical, patterns)
        return nlp, matcher
    except Exception:
        return None, None


@lru_cache(maxsize=1)
def get_spacy_backend():
    """Cache spaCy initialization once per process."""
    return _load_spacy_matcher()


def get_skill_extractor_backend() -> str:
    """Return the active skill extraction engine name."""
    nlp, _ = get_spacy_backend()
    return "spaCy PhraseMatcher + Regex" if nlp is not None else "Regex Keyword Taxonomy"


def redact_pii(text: str, redact_education: bool = True) -> str:
    """Redact emails, phone numbers, URLs, top-line candidate names, and optionally college names."""
    if not text:
        return ""
    cleaned = _URL_RE.sub(" [URL] ", text)
    cleaned = _EMAIL_RE.sub(" [EMAIL] ", cleaned)
    cleaned = _PHONE_RE.sub(" [PHONE] ", cleaned)

    # Redact standalone name lines (e.g., header line of a resume)
    lines = cleaned.splitlines()
    if lines:
        first_line = lines[0].strip()
        if len(first_line.split()) in {2, 3} and _COMMON_HONORIFIC_NAME_RE.match(first_line):
            lines[0] = "[CANDIDATE]"
    cleaned = "\n".join(lines)

    if redact_education:
        cleaned = _KNOWN_COLLEGES_RE.sub("[INSTITUTION]", cleaned)
        cleaned = _EDUCATION_ENTITY_RE.sub("[INSTITUTION]", cleaned)
        # Also normalize the institution tail of standard degree lines (e.g., "B.Tech in CS, <College> (2023)")
        cleaned = re.sub(
            r"(\b(?:b\.?tech|m\.?tech|b\.?e\.?|m\.?e\.?|b\.?sc|m\.?sc|bca|mca|mba|ph\.?d)[^,\n]*,\s*)[^(\n]+",
            r"\1[INSTITUTION] ",
            cleaned,
            flags=re.IGNORECASE,
        )

    return cleaned


def clean_text(text: str, redact_personal_info: bool = False, redact_education: bool = False) -> str:
    """Normalize resume or job description text for TF-IDF, classification, and similarity."""
    if not text:
        return ""

    working = text
    if redact_personal_info:
        working = redact_pii(working, redact_education=redact_education)

    working = _URL_RE.sub(" ", working)
    working = _EMAIL_RE.sub(" ", working)
    working = _PHONE_RE.sub(" ", working)
    working = _HANDLE_RE.sub(" ", working)

    # Replace bullet symbols and line breaks with spaces while preserving tech tokens like C++, C#, Node.js, CI/CD
    working = working.replace("•", " ").replace("·", " ").replace("|", " ")
    working = _NON_ALNUM_RE.sub(" ", working)
    working = working.lower()
    working = _WHITESPACE_RE.sub(" ", working).strip()
    return working


def extract_skills(text: str, use_spacy: bool = True) -> list[str]:
    """Extract canonical skills from raw text using optional spaCy PhraseMatcher + regex fallback."""
    if not text:
        return []

    found: set[str] = set()
    lowered = text.lower()

    if use_spacy:
        nlp, matcher = get_spacy_backend()
        if nlp is not None and matcher is not None:
            doc = nlp.make_doc(text)
            for match_id, _start, _end in matcher(doc):
                found.add(nlp.vocab.strings[match_id])

    # Always run carefully bounded regex patterns for tokens like C++, C#, CI/CD, Node.js, A/B testing
    for pattern, canonical in _SKILL_PATTERNS:
        if canonical in found:
            continue
        search_target = text if canonical in {"r", "c"} else lowered
        if pattern.search(search_target):
            # Avoid false positives on isolated lowercase "r" or "c" inside prose
            if canonical in {"r", "c"}:
                if not re.search(rf"(?:^|[,/|\s]){canonical.upper()}(?:$|[,/|\s])", text):
                    continue
            found.add(canonical)

    return sorted(found)


def group_skills(skills: Iterable[str]) -> dict[str, list[str]]:
    """Group canonical skills by domain for clean UI display."""
    grouped: dict[str, list[str]] = {}
    for skill in sorted(set(skills)):
        grp = get_skill_group(skill)
        grouped.setdefault(grp, []).append(skill)
    return grouped


def compute_skill_gap(resume_skills: Iterable[str], jd_skills: Iterable[str]) -> dict[str, object]:
    """Compare candidate skills against job description skills."""
    r_set = set(resume_skills)
    j_set = set(jd_skills)

    matched = sorted(r_set & j_set)
    missing = sorted(j_set - r_set)
    extra = sorted(r_set - j_set)

    coverage = (len(matched) / len(j_set) * 100.0) if j_set else 0.0
    return {
        "matched_skills": matched,
        "missing_skills": missing,
        "extra_skills": extra,
        "matched_count": len(matched),
        "missing_count": len(missing),
        "jd_skill_count": len(j_set),
        "coverage_pct": round(coverage, 1),
    }
