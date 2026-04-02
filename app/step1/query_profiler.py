from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from app.core.constants import (
    COMMON_CONTEXTUAL_REFERENCES,
    COMMON_SMALL_TALK_KEYWORDS,
    COMMON_URGENT_KEYWORDS,
    QUERY_TYPE_CONTEXTUAL,
    QUERY_TYPE_FRAGMENT,
    QUERY_TYPE_KEYWORD,
    QUERY_TYPE_NATURAL,
    QUERY_TYPE_UNKNOWN,
    QUERY_TYPE_URGENT,
)
from app.core.exceptions import InvalidFieldValueError
from app.step1.schemas import QueryProfile, SessionContext, Step1Input


# ============================================================
# Internal profiling result (advanced diagnostics)
# ============================================================

@dataclass(slots=True, frozen=True)
class QueryProfilingDiagnostics:
    cleaned_query: str
    token_count_estimate: int
    character_count: int
    keyword_score: float
    natural_score: float
    contextual_score: float
    urgency_score: float
    noise_score: float
    conversational_score: float
    complexity_score: float
    matched_contextual_markers: list[str]
    matched_urgent_markers: list[str]
    matched_small_talk_markers: list[str]


# ============================================================
# Query profiler
# ============================================================

class QueryProfiler:
    """
    Advanced structural profiler for Step 1.

    This module does not perform final semantic understanding.
    Instead, it analyzes the surface form and behavioral signals
    of the query in order to guide downstream modules.
    """

    STAGE_NAME: Final[str] = "query_profiling"

    SHORT_QUERY_TOKEN_THRESHOLD: Final[int] = 4
    LONG_QUERY_TOKEN_THRESHOLD: Final[int] = 12

    STRONG_CONTEXTUAL_PATTERNS: Final[tuple[str, ...]] = (
        "et",
        "et demain",
        "et la porte",
        "et le terminal",
        "and",
        "and tomorrow",
        "and the gate",
        "what about",
        "what about tomorrow",
        "و",
        "وماذا",
        "غدوة",
    )

    FRAGMENT_HINT_PATTERNS: Final[tuple[str, ...]] = (
        "où ",
        "where ",
        "porte ",
        "gate ",
        "terminal ",
        "wifi",
        "bagage cabine",
        "liquides",
        "salle de prière",
        "prayer room",
    )

    SMALL_TALK_PATTERNS: Final[tuple[str, ...]] = tuple(
        keyword.lower() for keyword in COMMON_SMALL_TALK_KEYWORDS
    )

    URGENCY_PATTERNS: Final[tuple[str, ...]] = tuple(
        keyword.lower() for keyword in COMMON_URGENT_KEYWORDS
    )

    CONTEXTUAL_PATTERNS: Final[tuple[str, ...]] = tuple(
        keyword.lower() for keyword in COMMON_CONTEXTUAL_REFERENCES
    )

    TOKEN_REGEX: Final[re.Pattern[str]] = re.compile(r"\b\w+\b", re.UNICODE)

    @classmethod
    def profile(
        cls,
        step_input: Step1Input,
    ) -> tuple[QueryProfile, QueryProfilingDiagnostics]:
        """
        Build an advanced structural profile of the user query.

        Returns:
            tuple[QueryProfile, QueryProfilingDiagnostics]
        """

        if not isinstance(step_input, Step1Input):
            raise InvalidFieldValueError(
                field_name="step_input",
                field_value=step_input,
                expected="Step1Input",
                stage=cls.STAGE_NAME,
            )

        cleaned_query = cls._clean_query(step_input.user_query)
        tokens = cls._tokenize(cleaned_query)
        lowered_query = cleaned_query.lower()

        character_count = len(cleaned_query)
        token_count_estimate = len(tokens)

        matched_contextual_markers = cls._find_matches(
            lowered_query,
            cls.CONTEXTUAL_PATTERNS,
        )
        matched_urgent_markers = cls._find_matches(
            lowered_query,
            cls.URGENCY_PATTERNS,
        )
        matched_small_talk_markers = cls._find_matches(
            lowered_query,
            cls.SMALL_TALK_PATTERNS,
        )

        keyword_score = cls._compute_keyword_score(
            lowered_query=lowered_query,
            token_count=token_count_estimate,
        )
        natural_score = cls._compute_natural_score(
            cleaned_query=cleaned_query,
            token_count=token_count_estimate,
        )
        contextual_score = cls._compute_contextual_score(
            lowered_query=lowered_query,
            session_context=step_input.session_context,
            matched_contextual_markers=matched_contextual_markers,
        )
        urgency_score = cls._compute_urgency_score(
            lowered_query=lowered_query,
            matched_urgent_markers=matched_urgent_markers,
        )
        noise_score = cls._compute_noise_score(
            cleaned_query=cleaned_query,
            token_count=token_count_estimate,
        )
        conversational_score = cls._compute_conversational_score(
            lowered_query=lowered_query,
            matched_small_talk_markers=matched_small_talk_markers,
            token_count=token_count_estimate,
        )
        complexity_score = cls._compute_complexity_score(
            token_count=token_count_estimate,
            lowered_query=lowered_query,
        )

        query_type = cls._decide_query_type(
            keyword_score=keyword_score,
            natural_score=natural_score,
            contextual_score=contextual_score,
            urgency_score=urgency_score,
            token_count=token_count_estimate,
            lowered_query=lowered_query,
        )

        profile = QueryProfile(
            query_type=query_type,
            is_short_query=token_count_estimate <= cls.SHORT_QUERY_TOKEN_THRESHOLD,
            is_conversational=conversational_score >= 0.50,
            is_context_dependent=contextual_score >= 0.50,
            is_urgent=urgency_score >= 0.50,
            has_noise=noise_score >= 0.50,
            token_count_estimate=token_count_estimate,
            character_count=character_count,
        )

        diagnostics = QueryProfilingDiagnostics(
            cleaned_query=cleaned_query,
            token_count_estimate=token_count_estimate,
            character_count=character_count,
            keyword_score=keyword_score,
            natural_score=natural_score,
            contextual_score=contextual_score,
            urgency_score=urgency_score,
            noise_score=noise_score,
            conversational_score=conversational_score,
            complexity_score=complexity_score,
            matched_contextual_markers=matched_contextual_markers,
            matched_urgent_markers=matched_urgent_markers,
            matched_small_talk_markers=matched_small_talk_markers,
        )

        return profile, diagnostics

    # ========================================================
    # Core helpers
    # ========================================================

    @classmethod
    def _clean_query(cls, query: str) -> str:
        cleaned = re.sub(r"\s+", " ", query).strip()
        return cleaned

    @classmethod
    def _tokenize(cls, query: str) -> list[str]:
        return cls.TOKEN_REGEX.findall(query)

    @classmethod
    def _find_matches(
        cls,
        lowered_query: str,
        candidates: tuple[str, ...],
    ) -> list[str]:
        matches: list[str] = []
        for candidate in candidates:
            if candidate and candidate in lowered_query:
                matches.append(candidate)
        return matches

    # ========================================================
    # Scoring functions
    # ========================================================

    @classmethod
    def _compute_keyword_score(
        cls,
        *,
        lowered_query: str,
        token_count: int,
    ) -> float:
        score = 0.0

        if token_count <= 3:
            score += 0.55
        elif token_count <= 5:
            score += 0.30

        if "?" not in lowered_query:
            score += 0.10

        for hint in cls.FRAGMENT_HINT_PATTERNS:
            if hint in lowered_query:
                score += 0.15
                break

        return min(score, 1.0)

    @classmethod
    def _compute_natural_score(
        cls,
        *,
        cleaned_query: str,
        token_count: int,
    ) -> float:
        score = 0.0
        lowered = cleaned_query.lower()

        if "?" in cleaned_query:
            score += 0.20

        if token_count >= 6:
            score += 0.35
        elif token_count >= 4:
            score += 0.20

        natural_markers = (
            "où",
            "où est",
            "where is",
            "what is",
            "can i",
            "je peux",
            "est-ce que",
            "how can",
            "comment",
            "quelles sont",
            "what are",
        )

        for marker in natural_markers:
            if marker in lowered:
                score += 0.30
                break

        if cleaned_query[:1].isupper():
            score += 0.05

        return min(score, 1.0)

    @classmethod
    def _compute_contextual_score(
        cls,
        *,
        lowered_query: str,
        session_context: SessionContext,
        matched_contextual_markers: list[str],
    ) -> float:
        score = 0.0

        if matched_contextual_markers:
            score += 0.55

        if len(lowered_query.split()) <= 4:
            score += 0.10

        if session_context.turns:
            score += 0.15

            previous_user_turn_exists = any(
                turn.role == "user" for turn in session_context.turns
            )
            if previous_user_turn_exists:
                score += 0.10

        contextual_pronouns = (
            "et",
            "and",
            "ça",
            "cela",
            "celui-là",
            "that",
            "it",
            "ce vol",
            "ce terminal",
            "cette porte",
            "demain",
            "tomorrow",
            "غدوة",
        )

        for item in contextual_pronouns:
            if item in lowered_query:
                score += 0.15
                break

        return min(score, 1.0)

    @classmethod
    def _compute_urgency_score(
        cls,
        *,
        lowered_query: str,
        matched_urgent_markers: list[str],
    ) -> float:
        score = 0.0

        if matched_urgent_markers:
            score += 0.60

        if "!" in lowered_query:
            score += 0.15

        urgent_patterns = (
            "now",
            "maintenant",
            "tout de suite",
            "immédiatement",
            "asap",
            "vite",
            "urgent",
        )

        for pattern in urgent_patterns:
            if pattern in lowered_query:
                score += 0.20
                break

        return min(score, 1.0)

    @classmethod
    def _compute_noise_score(
        cls,
        *,
        cleaned_query: str,
        token_count: int,
    ) -> float:
        score = 0.0

        repeated_punctuation = len(re.findall(r"[!?]{2,}", cleaned_query))
        excessive_spaces = 1 if "  " in cleaned_query else 0
        symbol_density = len(re.findall(r"[^\\w\\sÀ-ÿ؟]", cleaned_query))

        if repeated_punctuation > 0:
            score += 0.25

        if excessive_spaces > 0:
            score += 0.10

        if token_count > 0 and symbol_density / max(len(cleaned_query), 1) > 0.15:
            score += 0.25

        if len(cleaned_query) > 0 and cleaned_query.isupper():
            score += 0.20

        short_unstructured = token_count <= 2 and "?" not in cleaned_query
        if short_unstructured:
            score += 0.10

        return min(score, 1.0)

    @classmethod
    def _compute_conversational_score(
        cls,
        *,
        lowered_query: str,
        matched_small_talk_markers: list[str],
        token_count: int,
    ) -> float:
        score = 0.0

        if matched_small_talk_markers:
            score += 0.70

        conversational_markers = (
            "merci",
            "thanks",
            "thank you",
            "bonjour",
            "salut",
            "hello",
            "hi",
            "svp",
            "please",
        )

        for marker in conversational_markers:
            if marker in lowered_query:
                score += 0.15
                break

        if token_count <= 4:
            score += 0.05

        return min(score, 1.0)

    @classmethod
    def _compute_complexity_score(
        cls,
        *,
        token_count: int,
        lowered_query: str,
    ) -> float:
        score = 0.0

        if token_count >= cls.LONG_QUERY_TOKEN_THRESHOLD:
            score += 0.40
        elif token_count >= 8:
            score += 0.25

        multi_aspect_markers = (
            "et",
            "and",
            "with",
            "avec",
            "plus",
            "also",
            "ainsi que",
            "ainsi",
            "together with",
        )

        marker_hits = 0
        for marker in multi_aspect_markers:
            if marker in lowered_query:
                marker_hits += 1

        if marker_hits >= 2:
            score += 0.30
        elif marker_hits == 1:
            score += 0.15

        question_depth_markers = (
            "conditions",
            "règles",
            "requirements",
            "comment",
            "how",
            "quelles sont",
            "what are",
        )

        for marker in question_depth_markers:
            if marker in lowered_query:
                score += 0.20
                break

        return min(score, 1.0)

    # ========================================================
    # Decision function
    # ========================================================

    @classmethod
    def _decide_query_type(
        cls,
        *,
        keyword_score: float,
        natural_score: float,
        contextual_score: float,
        urgency_score: float,
        token_count: int,
        lowered_query: str,
    ) -> str:
        if urgency_score >= 0.60:
            return QUERY_TYPE_URGENT

        if contextual_score >= 0.60:
            return QUERY_TYPE_CONTEXTUAL

        if keyword_score >= 0.55 and token_count <= 4:
            return QUERY_TYPE_KEYWORD

        if natural_score >= 0.45 and token_count >= 4:
            return QUERY_TYPE_NATURAL

        fragment_patterns = (
            "wifi",
            "porte",
            "gate",
            "terminal",
            "bagage cabine",
            "liquides",
            "où salle",
            "where prayer room",
        )

        for pattern in fragment_patterns:
            if pattern in lowered_query:
                return QUERY_TYPE_FRAGMENT

        return QUERY_TYPE_UNKNOWN