from dataclasses import dataclass
from difflib import SequenceMatcher
from enum import Enum
import re

from app.db.models import Memory
from app.schemas.memory_extraction import MemoryCandidate


class DeduplicationDecisionType(str, Enum):
    """Decision returned when comparing a candidate to existing user memories."""

    NEW = "new"
    DUPLICATE = "duplicate"
    UPDATE = "update"
    CONFLICT = "conflict"


@dataclass(frozen=True)
class DeduplicationDecision:
    """Result of comparing a memory candidate against existing memories."""

    decision: DeduplicationDecisionType
    target_memory: Memory | None = None
    similarity: float = 0.0
    reason: str = ""


_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
        "user",
        "users",
    }
)

_NEGATION_TOKENS = frozenset(
    {
        "not",
        "no",
        "never",
        "dont",
        "doesnt",
        "didnt",
        "wont",
        "cant",
        "cannot",
        "avoid",
        "avoids",
        "dislike",
        "dislikes",
        "stop",
        "stopped",
        "longer",
        "instead",
        "replaced",
        "removed",
        "dropped",
    }
)


def normalize_text(text: str) -> str:
    """Normalize text for deterministic comparison."""

    lowered = text.lower().strip()
    lowered = lowered.replace("'", "").replace("\u2019", "")
    # Keep alphanumeric characters, whitespace, and tech symbols (+, #, ., -, /)
    cleaned = re.sub(r"[^a-z0-9+#.\-/\s]", " ", lowered)
    # Strip trailing/standalone periods or punctuation noise
    cleaned = re.sub(r"(?<!\w)[.\-/]+|[.\-/]+(?!\w)", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def tokenize(text: str) -> set[str]:
    """Return meaningful normalized tokens excluding common stopwords."""

    normalized = normalize_text(text)
    if not normalized:
        return set()

    return {
        token
        for token in normalized.split()
        if len(token) > 1 and token not in _STOPWORDS
    }


def compute_similarity(text_a: str, text_b: str) -> float:
    """Compute a normalized similarity score in [0.0, 1.0]."""

    norm_a = normalize_text(text_a)
    norm_b = normalize_text(text_b)

    if not norm_a or not norm_b:
        return 0.0

    if norm_a == norm_b:
        return 1.0

    seq_ratio = SequenceMatcher(None, norm_a, norm_b).ratio()

    tokens_a = tokenize(norm_a)
    tokens_b = tokenize(norm_b)

    if tokens_a and tokens_b:
        union = tokens_a | tokens_b
        intersection = tokens_a & tokens_b
        jaccard = len(intersection) / len(union)
    else:
        jaccard = 0.0

    return round(max(seq_ratio, jaccard), 4)


def _has_negation_difference(text_a: str, text_b: str) -> bool:
    """Detect whether one statement negates or reverses polarity of the other."""

    words_a = set(normalize_text(text_a).split())
    words_b = set(normalize_text(text_b).split())

    neg_a = bool(words_a & _NEGATION_TOKENS)
    neg_b = bool(words_b & _NEGATION_TOKENS)

    return neg_a != neg_b


def _shares_core_subject_with_different_tail(text_a: str, text_b: str) -> bool:
    """
    Detect potential conflicting statements such as:
    - 'User prefers concise responses' vs 'User prefers detailed explanations'
    - 'Project uses PostgreSQL' vs 'Project uses MongoDB'
    """

    tokens_a = tokenize(text_a)
    tokens_b = tokenize(text_b)

    if not tokens_a or not tokens_b:
        return False

    shared = tokens_a & tokens_b
    diff_a = tokens_a - tokens_b
    diff_b = tokens_b - tokens_a

    # Require at least one shared meaningful token and mutually different tokens
    if not shared or not diff_a or not diff_b:
        return False

    overlap_ratio = len(shared) / min(len(tokens_a), len(tokens_b))
    return overlap_ratio >= 0.4


def evaluate_deduplication(
    candidate: MemoryCandidate,
    existing_memories: list[Memory],
    *,
    duplicate_threshold: float = 0.80,
    update_threshold: float = 0.50,
    explicit_update_min_confidence: float = 0.80,
) -> DeduplicationDecision:
    """
    Compare a validated memory candidate against existing memories for the same user.

    Resolution policy (conservative):
    - Case A (NEW): No duplicate, update, or conflict detected.
    - Case B (DUPLICATE): Equivalent memory already exists (avoid duplicate record).
    - Case C (UPDATE): Candidate clearly and explicitly updates an existing memory.
    - Case D (CONFLICT): Candidate conflicts with an existing memory without clear
      evidence that the previous memory is outdated; retain existing memory.
    """

    if not existing_memories:
        return DeduplicationDecision(
            decision=DeduplicationDecisionType.NEW,
            reason="No existing memories for comparison.",
        )

    candidate_norm = normalize_text(candidate.content)

    # 1. Exact normalized match check across all existing memories.
    for memory in existing_memories:
        if normalize_text(memory.content) == candidate_norm:
            return DeduplicationDecision(
                decision=DeduplicationDecisionType.DUPLICATE,
                target_memory=memory,
                similarity=1.0,
                reason="Exact normalized duplicate of existing memory.",
            )

    # 2. If candidate explicitly claims to update a specific existing memory.
    if (
        candidate.action_hint == "update"
        and candidate.updates_existing_content
    ):
        best_ref_match: Memory | None = None
        best_ref_score = 0.0

        for memory in existing_memories:
            score = compute_similarity(
                candidate.updates_existing_content,
                memory.content,
            )
            if score > best_ref_score:
                best_ref_score = score
                best_ref_match = memory

        if best_ref_match is not None and best_ref_score >= update_threshold:
            if candidate.confidence >= explicit_update_min_confidence:
                return DeduplicationDecision(
                    decision=DeduplicationDecisionType.UPDATE,
                    target_memory=best_ref_match,
                    similarity=best_ref_score,
                    reason=(
                        "Candidate explicitly updates an existing memory "
                        "with sufficient confidence."
                    ),
                )
            return DeduplicationDecision(
                decision=DeduplicationDecisionType.CONFLICT,
                target_memory=best_ref_match,
                similarity=best_ref_score,
                reason=(
                    "Candidate proposed an update without sufficient confidence; "
                    "retaining existing memory."
                ),
            )

    # 3. Find the closest existing memory by similarity.
    best_memory: Memory | None = None
    best_similarity = 0.0

    for memory in existing_memories:
        score = compute_similarity(candidate.content, memory.content)
        if score > best_similarity:
            best_similarity = score
            best_memory = memory

    if best_memory is None:
        return DeduplicationDecision(
            decision=DeduplicationDecisionType.NEW,
            reason="No matching existing memory found.",
        )

    negation_conflict = _has_negation_difference(
        candidate.content,
        best_memory.content,
    )
    same_type = best_memory.memory_type == candidate.memory_type.value

    # 4. High similarity check.
    if best_similarity >= duplicate_threshold:
        if negation_conflict:
            if (
                candidate.action_hint == "update"
                and candidate.confidence >= explicit_update_min_confidence
            ):
                return DeduplicationDecision(
                    decision=DeduplicationDecisionType.UPDATE,
                    target_memory=best_memory,
                    similarity=best_similarity,
                    reason=(
                        "High-similarity explicit update replacing previous "
                        "memory polarity."
                    ),
                )
            return DeduplicationDecision(
                decision=DeduplicationDecisionType.CONFLICT,
                target_memory=best_memory,
                similarity=best_similarity,
                reason=(
                    "Candidate contradicts a high-similarity existing memory; "
                    "retaining existing memory conservatively."
                ),
            )

        return DeduplicationDecision(
            decision=DeduplicationDecisionType.DUPLICATE,
            target_memory=best_memory,
            similarity=best_similarity,
            reason="Semantically equivalent duplicate of existing memory.",
        )

    # 5. Moderate similarity check (update or conservative conflict).
    if best_similarity >= update_threshold and same_type:
        if candidate.action_hint == "update":
            if candidate.confidence >= explicit_update_min_confidence:
                return DeduplicationDecision(
                    decision=DeduplicationDecisionType.UPDATE,
                    target_memory=best_memory,
                    similarity=best_similarity,
                    reason=(
                        "Candidate explicitly updates a closely related "
                        "existing memory."
                    ),
                )
            return DeduplicationDecision(
                decision=DeduplicationDecisionType.CONFLICT,
                target_memory=best_memory,
                similarity=best_similarity,
                reason=(
                    "Candidate proposes an update below confidence threshold; "
                    "retaining existing memory."
                ),
            )

        if negation_conflict or _shares_core_subject_with_different_tail(
            candidate.content,
            best_memory.content,
        ):
            return DeduplicationDecision(
                decision=DeduplicationDecisionType.CONFLICT,
                target_memory=best_memory,
                similarity=best_similarity,
                reason=(
                    "Candidate may conflict with an existing memory without an "
                    "explicit update signal; retaining existing memory."
                ),
            )

    return DeduplicationDecision(
        decision=DeduplicationDecisionType.NEW,
        target_memory=None,
        similarity=best_similarity,
        reason="Candidate represents new information.",
    )
