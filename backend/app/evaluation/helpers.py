"""Shared deterministic helpers for agent evaluation."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from app.evaluation.models import (
    AgentEvaluationResult,
    CheckCategory,
    CheckResult,
)

# Leading markers permitted on heading or labeled section lines:
# Markdown hashes, numbered prefixes (1., 2)), bullets (-, *), and bold/italic markers.
_HEADING_PREFIX_RE = re.compile(
    r"^\s*(?:#{1,6}\s+|[-*•]\s+)?(?:\d+[.)]\s+)?[*_]{0,2}"
)


def is_finite_number(value: Any) -> bool:
    """
    Return True for finite Python or NumPy real scalar numbers.

    Explicitly rejects Python bool, numpy.bool_, complex numbers, NaN, and Inf.
    """

    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, (int, float, np.integer, np.floating)):
        return math.isfinite(float(value))
    return False


def _line_matches_heading(line: str, keyword: str) -> bool:
    """
    Return True when a line introduces a section containing `keyword`:
    - Markdown headings (`# Executive Summary`, `## 1. Dataset Overview`)
    - Numbered or bulleted section lines (`1. Data Types: ...`)
    - Bold or colon-labeled section lines (`**Overview**: ...`, `Data Types: ...`)
    - Short standalone heading lines (`Limitations and Recommendations`)
    """

    stripped = line.strip()
    if not stripped:
        return False

    kw = keyword.lower()
    is_markdown_heading = stripped.startswith("#")
    has_label_colon = ":" in stripped
    is_numbered_or_bold = bool(
        re.match(r"^(?:\d+[.)]\s+|[*_]{1,2}\s*[A-Za-z])", stripped)
    )

    if is_markdown_heading:
        return kw in stripped.lower()

    if is_numbered_or_bold:
        # Restrict match to the heading/label prefix when a colon is present,
        # otherwise to short heading lines.
        target = stripped.split(":", 1)[0] if has_label_colon else stripped
        if len(target) <= 100 and kw in target.lower():
            return True

    if has_label_colon:
        label = _HEADING_PREFIX_RE.sub("", stripped.split(":", 1)[0]).strip(" *_")
        if len(label) <= 80 and kw in label.lower():
            return True

    # Short standalone heading line without trailing sentence punctuation.
    cleaned = _HEADING_PREFIX_RE.sub("", stripped).strip(" *_")
    if (
        len(cleaned) <= 80
        and not cleaned.endswith((".", "!", "?"))
        and kw in cleaned.lower()
    ):
        return True

    return False


def text_has_section(
    text: str,
    keywords: tuple[str, ...],
    *,
    heading_only: bool = True,
) -> bool:
    """
    Check whether text contains any of the supplied section keywords.

    When `heading_only=True` (default), matches only heading-like or labeled
    section lines to reduce false positives from ordinary prose.
    When `heading_only=False`, performs a case-insensitive substring check
    (used for disclosure statements that legitimately appear in body prose).
    """

    if not isinstance(text, str) or not text.strip():
        return False

    if not heading_only:
        lowered = text.lower()
        return any(keyword.lower() in lowered for keyword in keywords)

    lines = text.splitlines()
    return any(
        _line_matches_heading(line, keyword)
        for line in lines
        for keyword in keywords
    )


def normalize_heading_match(text: str, heading: str) -> bool:
    """Check whether a section heading or phrase appears in text."""

    if not isinstance(text, str) or not text.strip():
        return False
    pattern = re.escape(heading.lower()).replace(r"\ ", r"[\s\-_/]+")
    return re.search(pattern, text.lower()) is not None


def _compute_ratio(passed: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return round(passed / total, 4)


def build_evaluation_result(
    agent_name: str,
    checks: list[CheckResult],
    details: dict[str, Any] | None = None,
) -> AgentEvaluationResult:
    """
    Build an AgentEvaluationResult computing counts and scores transparently
    from the actual CheckResult list.
    """

    total_checks = len(checks)
    passed_checks = sum(1 for check in checks if check.passed)
    failed_checks = total_checks - passed_checks

    det_checks = [c for c in checks if c.category == CheckCategory.DETERMINISTIC]
    qual_checks = [c for c in checks if c.category == CheckCategory.QUALITATIVE_TEXT]

    det_passed = sum(1 for c in det_checks if c.passed)
    qual_passed = sum(1 for c in qual_checks if c.passed)

    merged_details: dict[str, Any] = {
        "deterministic_total": len(det_checks),
        "deterministic_passed": det_passed,
        "deterministic_score": (
            _compute_ratio(det_passed, len(det_checks)) if det_checks else None
        ),
        "qualitative_total": len(qual_checks),
        "qualitative_passed": qual_passed,
        "qualitative_score": (
            _compute_ratio(qual_passed, len(qual_checks)) if qual_checks else None
        ),
    }
    if details:
        merged_details.update(details)

    return AgentEvaluationResult(
        agent_name=agent_name,
        overall_score=_compute_ratio(passed_checks, total_checks),
        total_checks=total_checks,
        passed_checks=passed_checks,
        failed_checks=failed_checks,
        checks=checks,
        details=merged_details,
    )
