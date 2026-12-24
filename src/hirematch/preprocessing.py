"""NLP preprocessing and structured extraction for resumes and job descriptions.

Extracts:
- Normalized, cleaned text
- Logical document sections (e.g., Skills, Experience, Education, Required vs Preferred)
- Canonicalized skills with alias normalization ("JS" -> "JavaScript", "k8s" -> "Kubernetes")
- Total years of experience and structured experience entries
- Highest degree level and structured education entries
- Key entities (emails, URLs, phones, years, degree terms, job role signals, certifications)
"""

from __future__ import annotations

import re
from datetime import datetime

from hirematch.schemas import EducationItem, ExperienceItem, ParsedDocument
from hirematch.taxonomy import (
    EXACT_ALIAS_TO_CANONICAL,
    LOWER_ALIAS_TO_CANONICAL,
    SKILL_CATEGORY,
)

# Current reference year for "Present" / "Current" end dates.
CURRENT_YEAR = min(datetime.now().year, 2026)

# Precompiled regex patterns sorted longest-first so "scikit-learn" or "react.js"
# matches before shorter substrings like "react".
def _build_skill_pattern(alias: str, case_sensitive: bool) -> re.Pattern[str]:
    escaped = re.escape(alias)
    # Use custom word-ish boundaries that handle punctuation inside skills (C++, C#, CI/CD, Node.js).
    left = r"(?<![A-Za-z0-9_])"
    right = r"(?![A-Za-z0-9_+#])"
    if alias == "C++":
        right = r"(?![A-Za-z0-9_])"
    elif alias == "C#":
        right = r"(?![A-Za-z0-9_])"
    elif alias == "Go":
        # Avoid matching ordinary prose verbs like "Go to", "Go through", "Go live".
        right = r"(?![A-Za-z0-9_+#]|\s+(?:to|with|through|live|back|into|above|beyond|further|on|out|over)\b)"
        left = r"(?<![A-Za-z0-9_])"
    elif alias == "R":
        # Match uppercase standalone "R" only when flanked by list/code separators or stats context.
        left = r"(?:(?<=^)|(?<=[\s,;/(\[]))"
        right = r"(?=$|[\s,;/)}\]]|\s+(?:programming|language|studio|scripts?|packages?))"
    elif alias == "TF":
        left = r"(?<![A-Za-z0-9_-])"
        right = r"(?![A-Za-z0-9_-])"
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(f"{left}{escaped}{right}", flags)


_COMPILED_SKILL_PATTERNS: list[tuple[str, re.Pattern[str]]] = []
_ALL_ALIASES: list[tuple[str, str, bool]] = [
    (alias, canonical, False) for alias, canonical in LOWER_ALIAS_TO_CANONICAL.items()
] + [
    (alias, canonical, True) for alias, canonical in EXACT_ALIAS_TO_CANONICAL.items()
]
# Longest alias first; break ties by preferring case-sensitive exact tokens.
_ALL_ALIASES.sort(key=lambda item: (-len(item[0]), not item[2], item[0]))

for _alias, _canonical, _is_cs in _ALL_ALIASES:
    _COMPILED_SKILL_PATTERNS.append((_canonical, _build_skill_pattern(_alias, _is_cs)))

# Bullet characters commonly pasted from PDFs/Word documents.
_BULLET_RE = re.compile(r"[\u2022\u2023\u25e6\u2043\u2219\u25aa\u25cf\uf0b7]")
_WHITESPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

# Section header keywords mapped to normalized section keys.
_SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "summary": ("summary", "profile", "objective", "about", "about the role", "overview", "role overview"),
    "skills": ("skills", "technical skills", "core competencies", "technologies", "tech stack", "tools & technologies", "key skills"),
    "experience": ("experience", "work experience", "professional experience", "employment", "internships", "internship experience", "career history"),
    "projects": ("projects", "academic projects", "key projects", "selected projects", "personal projects"),
    "education": ("education", "academic background", "academics", "qualifications & education"),
    "certifications": ("certifications", "certificates", "licenses & certifications", "courses"),
    "required": (
        "requirements",
        "required qualifications",
        "required skills",
        "must have",
        "must-have",
        "minimum qualifications",
        "basic qualifications",
        "what you bring",
        "qualifications",
        "what we're looking for",
        "what we are looking for",
    ),
    "preferred": (
        "preferred qualifications",
        "preferred skills",
        "preferred",
        "nice to have",
        "nice-to-have",
        "bonus",
        "bonus points",
        "plus",
        "good to have",
        "optional",
    ),
    "responsibilities": (
        "responsibilities",
        "what you'll do",
        "what you will do",
        "key responsibilities",
        "duties",
        "role responsibilities",
    ),
}

_HEADER_LOOKUP: dict[str, str] = {}
for _sec_key, _phrases in _SECTION_ALIASES.items():
    for _p in _phrases:
        _HEADER_LOOKUP[_p] = _sec_key

# Experience duration regexes.
_EXPLICIT_YEARS_RE = re.compile(
    r"\b(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:to|-|–)?\s*(\d{1,2})?\s*years?\s+(?:of\s+)?(?:[\w/+-]+\s+){0,3}?experience\b",
    re.IGNORECASE,
)
_MONTHS_EXP_RE = re.compile(r"\b(\d{1,2})\s*\+?\s*months?\s+(?:of\s+)?(?:[\w/+-]+\s+){0,2}?experience\b", re.IGNORECASE)
_DATE_RANGE_RE = re.compile(
    r"\b(?:(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+)?((?:19|20)\d{2})\s*(?:-|–|—|to)\s*"
    r"(?:(?:(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+)?((?:19|20)\d{2})|(present|current|now|ongoing))\b",
    re.IGNORECASE,
)
_MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}

# Degree matching ordered from highest to lowest level.
_DEGREE_PATTERNS: tuple[tuple[int, str, re.Pattern[str]], ...] = (
    (4, "PhD", re.compile(r"\b(?:ph\.?\s?d\.?|doctorate|doctor of philosophy)\b", re.IGNORECASE)),
    (
        3,
        "Master's",
        re.compile(
            r"\b(?:m\.?\s?s\.?(?:\s+in)?|m\.?\s?sc\.?|m\.?\s?tech\.?|m\.?\s?eng\.?|master(?:'s|\s+of|\s+in)?|mba)\b",
            re.IGNORECASE,
        ),
    ),
    (
        2,
        "Bachelor's",
        re.compile(
            r"\b(?:b\.?\s?s\.?(?:\s+in)?|b\.?\s?sc\.?|b\.?\s?tech\.?|b\.?\s?e\.?|b\.?\s?eng\.?|bachelor(?:'s|\s+of|\s+in)?|undergraduate degree)\b",
            re.IGNORECASE,
        ),
    ),
    (
        1,
        "Associate/Diploma",
        re.compile(r"\b(?:associate(?:'s|\s+degree)?|a\.?\s?s\.?|diploma in)\b", re.IGNORECASE),
    ),
)

_FIELD_RE = re.compile(
    r"\b(?:in|of)\s+(computer science|artificial intelligence|machine learning|data science|software engineering|"
    r"information technology|electrical engineering|computer engineering|mathematics|statistics|physics|analytics|"
    r"ai\s*(?:&|and)\s*ml|cs)\b",
    re.IGNORECASE,
)
_INSTITUTION_RE = re.compile(
    r"\b([A-Z][A-Za-z&.'-]+(?:\s+[A-Z][A-Za-z&.'-]+){0,5}\s+(?:University|Institute|College|School|Tech|Academy|Polytechnic))\b"
)
_CERT_RE = re.compile(
    r"\b((?:AWS|Google|Microsoft|Azure|GCP|TensorFlow|DeepLearning\.AI|Coursera|Databricks|Snowflake|Oracle|HashiCorp)"
    r"[^,\n;]{0,45}?(?:Certified|Certification|Certificate|Specialist|Associate|Professional|Engineer))\b",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_URL_RE = re.compile(r"(?:https?://|www\.)[^\s,;)\]]+|(?:github|linkedin)\.com/[A-Za-z0-9._/-]+", re.IGNORECASE)
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_PREFERRED_LINE_RE = re.compile(
    r"\b(?:preferred|nice to have|nice-to-have|bonus|a plus|is a plus|optional|good to have|ideally|familiarity with)\b",
    re.IGNORECASE,
)
_REQUIRED_LINE_RE = re.compile(
    r"\b(?:required|must have|must-have|minimum|essential|strong proficiency|proficiency in|experience with|hands-on)\b",
    re.IGNORECASE,
)
_ROLE_SIGNAL_RE = re.compile(
    r"\b((?:senior|junior|entry[- ]level|associate|lead|staff|principal|ml|ai|data|software|backend|frontend|"
    r"full[- ]?stack|machine learning|nlp|computer vision|devops|cloud|analytics)?\s*"
    r"(?:engineer|scientist|analyst|developer|intern|researcher|architect|specialist))\b",
    re.IGNORECASE,
)


def clean_text(text: str) -> str:
    """Normalize line endings, bullets, and extra whitespace while keeping structure."""
    if not text:
        return ""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u00a0", " ")
    normalized = _BULLET_RE.sub("- ", normalized)
    # Remove invisible zero-width chars often left behind by PDF exporters.
    normalized = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", normalized)
    lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def normalize_for_vectorization(
    text: str,
    precomputed_skills: list[str] | None = None,
) -> str:
    """Produce a lowercased text string enriched with canonical skill tokens.

    Enriching the text with canonical names lets bag-of-words models like TF-IDF
    treat "JS" and "JavaScript" or "k8s" and "Kubernetes" consistently. Pass
    `precomputed_skills` from a `ParsedDocument` to avoid re-running regex extraction.
    """
    cleaned = clean_text(text)
    canonical_skills = precomputed_skills if precomputed_skills is not None else extract_skills(cleaned)
    extra_tokens = " ".join(s.lower().replace(" ", "_") for s in canonical_skills)
    return f"{cleaned.lower()} {extra_tokens}".strip()


def split_into_sections(text: str) -> dict[str, str]:
    """Segment a resume or job description into normalized sections."""
    cleaned = clean_text(text)
    if not cleaned:
        return {}

    sections: dict[str, list[str]] = {}
    current_key = "header"
    sections[current_key] = []

    for line in cleaned.split("\n"):
        stripped = line.strip()
        if not stripped:
            if sections[current_key]:
                sections[current_key].append("")
            continue

        candidate_header = re.sub(r"^[#*\-\s]+", "", stripped).rstrip(":*# ").strip().lower()
        # Only treat short standalone lines as section headings.
        if len(candidate_header) <= 45 and candidate_header in _HEADER_LOOKUP:
            current_key = _HEADER_LOOKUP[candidate_header]
            sections.setdefault(current_key, [])
            continue

        sections[current_key].append(stripped)

    return {
        key: "\n".join(lines).strip()
        for key, lines in sections.items()
        if "\n".join(lines).strip()
    }


def normalize_skill(term: str) -> str | None:
    """Map a raw skill string or alias to its canonical name, if known."""
    token = term.strip()
    if not token:
        return None
    if token in EXACT_ALIAS_TO_CANONICAL:
        return EXACT_ALIAS_TO_CANONICAL[token]
    return LOWER_ALIAS_TO_CANONICAL.get(token.lower())


def extract_skills(text: str) -> list[str]:
    """Extract and canonicalize known skills using boundary-safe longest-match rules."""
    if not text:
        return []
    found: set[str] = set()
    # Mask already-matched spans to prevent overlapping sub-matches (e.g., "Java" inside "JavaScript").
    working = text
    for canonical, pattern in _COMPILED_SKILL_PATTERNS:
        if canonical in found:
            # Skip redundant alias checks once this canonical skill is already found.
            continue
        match = pattern.search(working)
        if match:
            found.add(canonical)
            start, end = match.span()
            # Replace only the matched characters with spaces if long enough to shadow substrings
            # (e.g., "JavaScript" shadows "Java", "PostgreSQL" shadows "SQL" only if unwanted;
            # keep "SQL" discoverable when someone only writes "PostgreSQL"? Actually in hiring,
            # PostgreSQL implies SQL exposure — let's keep explicit masking for JS/Java, React/Next).
            if canonical in {"JavaScript", "TypeScript", "Spring Boot", "Tailwind CSS", "Node.js", "OpenCV"}:
                working = working[:start] + (" " * (end - start)) + working[end:]
    return sorted(found)


def _group_skills_by_category(skills: list[str]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for skill in skills:
        category = SKILL_CATEGORY.get(skill, "Other")
        grouped.setdefault(category, []).append(skill)
    return dict(sorted(grouped.items()))


def _merge_intervals(intervals: list[tuple[float, float]]) -> float:
    """Merge overlapping [start_year, end_year] intervals so concurrent roles aren't double-counted."""
    if not intervals:
        return 0.0
    ordered = sorted(intervals, key=lambda pair: pair[0])
    merged: list[tuple[float, float]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return sum(max(0.0, end - start) for start, end in merged)


def _parse_experience_dates(text: str) -> tuple[float, list[ExperienceItem]]:
    items: list[ExperienceItem] = []
    intervals: list[tuple[float, float]] = []

    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        for match in _DATE_RANGE_RE.finditer(stripped):
            m1, y1_str, m2, y2_str, present = match.groups()
            start_year = int(y1_str)
            start_month = _MONTH_MAP.get(m1.lower()[:4], _MONTH_MAP.get(m1.lower()[:3], 1)) if m1 else 1
            if present:
                end_year = CURRENT_YEAR
                end_month = 12
            else:
                end_year = int(y2_str)
                end_month = _MONTH_MAP.get(m2.lower()[:4], _MONTH_MAP.get(m2.lower()[:3], 12)) if m2 else 12

            if end_year < start_year or start_year < 1980 or start_year > CURRENT_YEAR + 1:
                continue
            start_num = start_year + (start_month - 1) / 12.0
            end_num = end_year + end_month / 12.0
            duration = round(max(0.08, end_num - start_num), 2)
            # Cap single suspicious ranges that span education-to-future errors.
            if duration > 45:
                continue
            intervals.append((start_num, end_num))

            title_part: str | None = None
            org_part: str | None = None
            before_date = stripped[: match.start()].strip(" |-–—•,")
            if " at " in before_date.lower():
                split_parts = re.split(r"\s+at\s+", before_date, maxsplit=1, flags=re.IGNORECASE)
                title_part = split_parts[0].strip(" ,|-")
                org_part = split_parts[1].strip(" ,|-")
            elif "|" in before_date:
                split_parts = [p.strip() for p in before_date.split("|") if p.strip()]
                if split_parts:
                    title_part = split_parts[0]
                if len(split_parts) > 1:
                    org_part = split_parts[1]
            elif " - " in before_date:
                split_parts = [p.strip() for p in before_date.split(" - ") if p.strip()]
                if split_parts:
                    title_part = split_parts[0]
                if len(split_parts) > 1:
                    org_part = split_parts[1]
            elif before_date:
                title_part = before_date[:80]

            items.append(
                ExperienceItem(
                    title=title_part or None,
                    organization=org_part or None,
                    start_year=start_year,
                    end_year=end_year,
                    duration_years=duration,
                    raw=stripped,
                )
            )

    return round(_merge_intervals(intervals), 2), items


def extract_experience(
    text: str,
    sections: dict[str, str],
    doc_type: str = "resume",
) -> tuple[float, bool, list[ExperienceItem]]:
    """Extract total years of experience and structured entries.

    For resumes, prefers merging date ranges inside the Experience section (falling
    back to explicit "X years of experience" statements). For job descriptions,
    prioritizes explicit minimum experience requirements ("2+ years of experience").
    """
    explicit_years: list[float] = []
    for match in _EXPLICIT_YEARS_RE.finditer(text):
        low = float(match.group(1))
        if low <= 30:
            explicit_years.append(low)
    for match in _MONTHS_EXP_RE.finditer(text):
        months = float(match.group(1))
        if months <= 36:
            explicit_years.append(round(months / 12.0, 2))

    # Avoid accidentally summing Education graduation date ranges as work experience.
    exp_text = sections.get("experience", "")
    if not exp_text and doc_type == "resume":
        non_edu = [v for k, v in sections.items() if k != "education"]
        exp_text = "\n".join(non_edu)

    range_years, items = _parse_experience_dates(exp_text) if exp_text else (0.0, [])

    if doc_type == "job":
        if explicit_years:
            return round(min(explicit_years) if len(explicit_years) > 1 else explicit_years[0], 2), True, items
        return 0.0, False, items

    # For resumes: take the larger of merged work ranges and explicit summary statements.
    if range_years > 0 and explicit_years:
        return round(max(range_years, max(explicit_years)), 2), True, items
    if range_years > 0:
        return range_years, True, items
    if explicit_years:
        return round(max(explicit_years), 2), True, items
    return 0.0, False, items


def extract_education(
    text: str,
    sections: dict[str, str],
    doc_type: str = "resume",
) -> tuple[int, list[EducationItem]]:
    """Extract degree level (0-4) and structured education entries.

    Uses the *highest* degree found for resumes, and the *minimum* degree
    mentioned for job descriptions (so "BS/MS" maps to Bachelor's, not Master's).
    """
    edu_text = sections.get("education", "") or sections.get("required", "") or text
    items: list[EducationItem] = []
    seen_keys: set[tuple[int, str | None, int | None]] = set()
    found_levels: list[int] = []

    for line in edu_text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        matched_line_levels: list[tuple[int, str]] = []
        for level, label, pattern in _DEGREE_PATTERNS:
            if pattern.search(stripped):
                matched_line_levels.append((level, label))
        if not matched_line_levels:
            continue

        # Record all distinct levels on the line (handles "BS/MS" cleanly for JDs).
        field_match = _FIELD_RE.search(stripped)
        inst_match = _INSTITUTION_RE.search(stripped)
        year_matches = _YEAR_RE.findall(stripped)
        year = int(year_matches[-1]) if year_matches else None
        field = field_match.group(1).strip().title() if field_match else None
        institution = inst_match.group(1).strip() if inst_match else None

        chosen_levels = matched_line_levels if doc_type == "job" else [matched_line_levels[0]]
        for level, label in chosen_levels:
            key = (level, field, year)
            if key not in seen_keys:
                seen_keys.add(key)
                found_levels.append(level)
                items.append(
                    EducationItem(
                        degree_level=level,
                        degree_label=label,
                        field=field,
                        institution=institution,
                        year=year,
                        raw=stripped,
                    )
                )

    if not found_levels and ("education" in sections or "required" in sections):
        return extract_education(text, {}, doc_type=doc_type)

    if not found_levels:
        return 0, items
    target_level = min(found_levels) if doc_type == "job" else max(found_levels)
    return target_level, items


def extract_entities(text: str) -> dict[str, list[str]]:
    """Extract lightweight structured entities without heavy external NER models."""
    emails = sorted(set(_EMAIL_RE.findall(text)))
    urls = sorted(set(_URL_RE.findall(text)))
    phones = sorted({p.strip() for p in _PHONE_RE.findall(text) if len(re.sub(r"\D", "", p)) >= 10})
    years = sorted(set(_YEAR_RE.findall(text)))
    institutions = sorted(set(_INSTITUTION_RE.findall(text)))
    certifications = sorted({m.strip(" .;-") for m in _CERT_RE.findall(text)})
    degrees = []
    for _, label, pattern in _DEGREE_PATTERNS:
        if pattern.search(text):
            degrees.append(label)
    role_signals = sorted({re.sub(r"\s+", " ", m).strip().title() for m in _ROLE_SIGNAL_RE.findall(text)})

    return {
        "emails": emails,
        "phones": phones,
        "urls": urls,
        "institutions": institutions,
        "degrees": degrees,
        "certifications": certifications,
        "role_signals": role_signals[:8],
        "years": years,
    }


def _infer_title(cleaned_text: str, sections: dict[str, str], doc_type: str) -> str | None:
    """Infer a document title from the first meaningful heading line."""
    lines = [ln.strip() for ln in cleaned_text.split("\n") if ln.strip()]
    if not lines:
        return None
    if doc_type == "job":
        first = re.sub(r"^(?:job title|position|role)\s*[:\-]\s*", "", lines[0], flags=re.IGNORECASE)
        return first[:90].strip()
    # For resumes, check line 1-2 for a role headline or return line 1 (often name/headline).
    for line in lines[:4]:
        if _ROLE_SIGNAL_RE.search(line) and "@" not in line and len(line) <= 80:
            return line
    return lines[0][:80]


def _extract_job_skill_tiers(cleaned_text: str, sections: dict[str, str]) -> tuple[list[str], list[str], list[str]]:
    """Separate a job description's skills into required vs preferred tiers."""
    required_chunks: list[str] = []
    preferred_chunks: list[str] = []

    if "required" in sections:
        required_chunks.append(sections["required"])
    if "preferred" in sections:
        preferred_chunks.append(sections["preferred"])
    if "responsibilities" in sections:
        required_chunks.append(sections["responsibilities"])
    if "skills" in sections:
        required_chunks.append(sections["skills"])

    # Scan individual lines for inline "nice to have" / "preferred" / "bonus" markers.
    for line in cleaned_text.split("\n"):
        if _PREFERRED_LINE_RE.search(line):
            preferred_chunks.append(line)
        elif _REQUIRED_LINE_RE.search(line):
            required_chunks.append(line)

    all_skills = extract_skills(cleaned_text)
    req_skills = set(extract_skills("\n".join(required_chunks))) if required_chunks else set()
    pref_skills = set(extract_skills("\n".join(preferred_chunks))) if preferred_chunks else set()

    # If a skill appears in both (e.g., mentioned in header and in preferred), preferred wins
    # only if it was explicitly NOT in a required section line.
    explicit_req_section = set(extract_skills(sections.get("required", "")))
    pref_only = pref_skills - explicit_req_section
    req_only = req_skills - pref_only

    # Fallback: if a short JD has no explicit required/preferred cues, treat all skills as required.
    if not req_only and not pref_only:
        req_only = set(all_skills)
    else:
        # Any uncategorized skill mentioned in the overview defaults to required.
        uncategorized = set(all_skills) - req_only - pref_only
        req_only |= uncategorized

    return sorted(all_skills), sorted(req_only), sorted(pref_only)


def parse_resume(text: str) -> ParsedDocument:
    """Parse raw resume text into a structured ParsedDocument."""
    cleaned = clean_text(text)
    sections = split_into_sections(cleaned)
    skills = extract_skills(cleaned)
    exp_years, exp_explicit, exp_items = extract_experience(cleaned, sections, doc_type="resume")
    highest_degree, edu_items = extract_education(cleaned, sections, doc_type="resume")
    entities = extract_entities(cleaned)
    title = _infer_title(cleaned, sections, doc_type="resume")

    return ParsedDocument(
        raw_text=text,
        cleaned_text=cleaned,
        doc_type="resume",
        title=title,
        sections=sections,
        skills=skills,
        required_skills=[],
        preferred_skills=[],
        skill_categories=_group_skills_by_category(skills),
        experience_years=exp_years,
        experience_explicit=exp_explicit,
        experience_items=exp_items,
        education_items=edu_items,
        highest_degree_level=highest_degree,
        entities=entities,
    )


def parse_job_description(text: str) -> ParsedDocument:
    """Parse raw job description text into a structured ParsedDocument."""
    cleaned = clean_text(text)
    sections = split_into_sections(cleaned)
    all_skills, required_skills, preferred_skills = _extract_job_skill_tiers(cleaned, sections)
    exp_years, exp_explicit, exp_items = extract_experience(cleaned, sections, doc_type="job")
    highest_degree, edu_items = extract_education(cleaned, sections, doc_type="job")
    entities = extract_entities(cleaned)
    title = _infer_title(cleaned, sections, doc_type="job")

    return ParsedDocument(
        raw_text=text,
        cleaned_text=cleaned,
        doc_type="job",
        title=title,
        sections=sections,
        skills=all_skills,
        required_skills=required_skills,
        preferred_skills=preferred_skills,
        skill_categories=_group_skills_by_category(all_skills),
        experience_years=exp_years,
        experience_explicit=exp_explicit,
        experience_items=exp_items,
        education_items=edu_items,
        highest_degree_level=highest_degree,
        entities=entities,
    )
