from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Final, Optional

from app.core.constants import (
    QUERY_TYPE_CONTEXTUAL,
)
from app.core.exceptions import (
    InvalidFieldValueError,
    RewritingError,
)
from app.step1.schemas import (
    QueryProfile,
    RewrittenQueries,
    SessionContext,
    SessionTurn,
    Step1Input,
)
from app.step1.normalizer import NormalizationResult


# ============================================================
# Diagnostics schema
# ============================================================

@dataclass(slots=True, frozen=True)
class ConversationRewritingDiagnostics:
    used_context: bool
    context_turn_count: int
    selected_reference_turn: Optional[str]
    rewrite_strategy: str
    confidence_score: float
    reasons: list[str] = field(default_factory=list)


# ============================================================
# Conversation rewriter
# ============================================================

class ConversationRewriter:
    """
    Rewrites context-dependent user queries into standalone queries.

    This module is intentionally conservative:
    - it uses recent conversation context
    - it tries to preserve user intent
    - it avoids hallucinating missing business facts
    """

    STAGE_NAME: Final[str] = "rewriting"

    MAX_CONTEXT_LOOKBACK: Final[int] = 6

    CONTEXTUAL_BRIDGE_PATTERNS: Final[tuple[str, ...]] = (
        "et",
        "et demain",
        "et la porte",
        "et le terminal",
        "et pour demain",
        "et pour le terminal",
        "et pour la porte",
        "and",
        "and tomorrow",
        "and the gate",
        "what about",
        "what about tomorrow",
        "و",
        "وماذا",
        "غدوة",
    )

    GATE_HINTS: Final[tuple[str, ...]] = (
        "porte",
        "gate",
    )

    TERMINAL_HINTS: Final[tuple[str, ...]] = (
        "terminal",
        "term",
        "t1",
        "t2",
        "t3",
    )

    DATE_HINTS: Final[tuple[str, ...]] = (
        "demain",
        "tomorrow",
        "aujourd'hui",
        "today",
        "ce soir",
        "tonight",
        "غدوة",
    )

    FLIGHT_REFERENCE_REGEX: Final[re.Pattern[str]] = re.compile(
        r"\b[A-Z]{2}\d{2,4}\b",
        re.UNICODE,
    )

    @classmethod
    def rewrite(
        cls,
        step_input: Step1Input,
        query_profile: QueryProfile,
        normalization_result: NormalizationResult,
    ) -> tuple[RewrittenQueries, ConversationRewritingDiagnostics]:
        if not isinstance(step_input, Step1Input):
            raise InvalidFieldValueError(
                field_name="step_input",
                field_value=step_input,
                expected="Step1Input",
                stage=cls.STAGE_NAME,
            )

        if not isinstance(query_profile, QueryProfile):
            raise InvalidFieldValueError(
                field_name="query_profile",
                field_value=query_profile,
                expected="QueryProfile",
                stage=cls.STAGE_NAME,
            )

        if not isinstance(normalization_result, NormalizationResult):
            raise InvalidFieldValueError(
                field_name="normalization_result",
                field_value=normalization_result,
                expected="NormalizationResult",
                stage=cls.STAGE_NAME,
            )

        normalized_query = normalization_result.normalized_query
        selected_language = step_input.selected_language
        session_context = step_input.session_context

        standalone_query = normalized_query
        reasons: list[str] = []
        rewrite_strategy = "identity"
        used_context = False
        selected_reference_turn: Optional[str] = None
        confidence_score = 0.30

        should_rewrite = cls._should_attempt_contextual_rewrite(
            query_profile=query_profile,
            normalized_query=normalized_query,
            session_context=session_context,
        )

        if should_rewrite:
            reference_turn = cls._select_reference_turn(session_context)

            if reference_turn is not None:
                used_context = True
                selected_reference_turn = reference_turn.text
                standalone_query, rewrite_strategy, confidence_score, local_reasons = (
                    cls._build_standalone_query(
                        normalized_query=normalized_query,
                        reference_turn=reference_turn,
                        selected_language=selected_language,
                    )
                )
                reasons.extend(local_reasons)
            else:
                reasons.append("No suitable reference turn found in session context.")
                confidence_score = 0.20
        else:
            reasons.append("Query did not require contextual rewriting.")
            confidence_score = 0.85

        rewritten_queries = RewrittenQueries(
            normalized_query=normalized_query,
            standalone_query=standalone_query,
            sparse_query=standalone_query,
            dense_query=standalone_query,
            multi_queries=[],
        )

        diagnostics = ConversationRewritingDiagnostics(
            used_context=used_context,
            context_turn_count=len(session_context.turns),
            selected_reference_turn=selected_reference_turn,
            rewrite_strategy=rewrite_strategy,
            confidence_score=confidence_score,
            reasons=reasons,
        )

        return rewritten_queries, diagnostics

    # ========================================================
    # Decision layer
    # ========================================================

    @classmethod
    def _should_attempt_contextual_rewrite(
        cls,
        *,
        query_profile: QueryProfile,
        normalized_query: str,
        session_context: SessionContext,
    ) -> bool:
        lowered = normalized_query.lower()

        if not session_context.turns:
            return False

        if query_profile.query_type == QUERY_TYPE_CONTEXTUAL:
            return True

        if query_profile.is_context_dependent:
            return True

        for pattern in cls.CONTEXTUAL_BRIDGE_PATTERNS:
            if pattern in lowered:
                return True

        short_query = query_profile.is_short_query and len(lowered.split()) <= 5
        if short_query:
            for hint in cls.GATE_HINTS + cls.TERMINAL_HINTS + cls.DATE_HINTS:
                if hint in lowered:
                    return True

        return False

    @classmethod
    def _select_reference_turn(
        cls,
        session_context: SessionContext,
    ) -> Optional[SessionTurn]:
        """
        Select the most recent user turn that can serve as a reference.
        Conservative strategy:
        - inspect recent turns only
        - prefer previous user turns
        - skip empty or trivial turns
        """
        candidate_turns = session_context.turns[-cls.MAX_CONTEXT_LOOKBACK :]

        for turn in reversed(candidate_turns):
            if turn.role != "user":
                continue

            cleaned = turn.text.strip()
            if not cleaned:
                continue

            if len(cleaned.split()) <= 1 and cleaned.lower() in {"ok", "oui", "yes", "merci", "thanks"}:
                continue

            return turn

        return None

    # ========================================================
    # Rewrite construction
    # ========================================================

    @classmethod
    def _build_standalone_query(
        cls,
        *,
        normalized_query: str,
        reference_turn: SessionTurn,
        selected_language: str,
    ) -> tuple[str, str, float, list[str]]:
        lowered = normalized_query.lower()
        reference_text = reference_turn.text.strip()
        reasons: list[str] = []

        if not reference_text:
            raise RewritingError(
                "Reference turn is empty and cannot be used for rewriting.",
                stage=cls.STAGE_NAME,
            )

        extracted_flight_reference = cls._extract_flight_reference(reference_text)

        # Case 1: gate follow-up
        if cls._contains_any(lowered, cls.GATE_HINTS):
            reasons.append("Detected gate-related contextual follow-up.")
            standalone = cls._rewrite_gate_followup(
                reference_text=reference_text,
                normalized_query=normalized_query,
                selected_language=selected_language,
                flight_reference=extracted_flight_reference,
            )
            return standalone, "gate_followup", 0.88, reasons

        # Case 2: terminal follow-up
        if cls._contains_any(lowered, cls.TERMINAL_HINTS):
            reasons.append("Detected terminal-related contextual follow-up.")
            standalone = cls._rewrite_terminal_followup(
                reference_text=reference_text,
                normalized_query=normalized_query,
                selected_language=selected_language,
                flight_reference=extracted_flight_reference,
            )
            return standalone, "terminal_followup", 0.86, reasons

        # Case 3: date/time follow-up
        if cls._contains_any(lowered, cls.DATE_HINTS):
            reasons.append("Detected date/time-related contextual follow-up.")
            standalone = cls._rewrite_datetime_followup(
                reference_text=reference_text,
                normalized_query=normalized_query,
                selected_language=selected_language,
            )
            return standalone, "datetime_followup", 0.80, reasons

        # Case 4: generic contextual merge
        reasons.append("Applied generic contextual merge strategy.")
        standalone = cls._rewrite_generic_followup(
            reference_text=reference_text,
            normalized_query=normalized_query,
            selected_language=selected_language,
        )
        return standalone, "generic_contextual_merge", 0.72, reasons

    # ========================================================
    # Specialized follow-up rewriting
    # ========================================================

    @classmethod
    def _rewrite_gate_followup(
        cls,
        *,
        reference_text: str,
        normalized_query: str,
        selected_language: str,
        flight_reference: Optional[str],
    ) -> str:
        if selected_language == "fr":
            if flight_reference:
                return f"Quelle est la porte du vol {flight_reference} mentionné précédemment ?"
            return f"Quelle est la porte associée à la demande précédente : {reference_text}"

        if selected_language == "en":
            if flight_reference:
                return f"What is the gate for flight {flight_reference} mentioned earlier?"
            return f"What is the gate related to the previous request: {reference_text}"

        if selected_language == "ar":
            if flight_reference:
                return f"ما هي بوابة الرحلة {flight_reference} المذكورة سابقا؟"
            return f"ما هي البوابة المرتبطة بالطلب السابق: {reference_text}"

        return f"{reference_text} | {normalized_query}"

    @classmethod
    def _rewrite_terminal_followup(
        cls,
        *,
        reference_text: str,
        normalized_query: str,
        selected_language: str,
        flight_reference: Optional[str],
    ) -> str:
        if selected_language == "fr":
            if flight_reference:
                return f"Quel est le terminal du vol {flight_reference} mentionné précédemment ?"
            return f"Quel est le terminal lié à la demande précédente : {reference_text}"

        if selected_language == "en":
            if flight_reference:
                return f"What is the terminal for flight {flight_reference} mentioned earlier?"
            return f"What is the terminal related to the previous request: {reference_text}"

        if selected_language == "ar":
            if flight_reference:
                return f"ما هو مبنى الرحلة {flight_reference} المذكورة سابقا؟"
            return f"ما هو المبنى المرتبط بالطلب السابق: {reference_text}"

        return f"{reference_text} | {normalized_query}"

    @classmethod
    def _rewrite_datetime_followup(
        cls,
        *,
        reference_text: str,
        normalized_query: str,
        selected_language: str,
    ) -> str:
        if selected_language == "fr":
            return f"{reference_text} {normalized_query}"

        if selected_language == "en":
            return f"{reference_text} {normalized_query}"

        if selected_language == "ar":
            return f"{reference_text} {normalized_query}"

        return f"{reference_text} {normalized_query}"

    @classmethod
    def _rewrite_generic_followup(
        cls,
        *,
        reference_text: str,
        normalized_query: str,
        selected_language: str,
    ) -> str:
        if selected_language == "fr":
            return f"En tenant compte de la demande précédente '{reference_text}', {normalized_query}"

        if selected_language == "en":
            return f"Considering the previous request '{reference_text}', {normalized_query}"

        if selected_language == "ar":
            return f"بالاعتماد على الطلب السابق '{reference_text}'، {normalized_query}"

        return f"{reference_text} {normalized_query}"

    # ========================================================
    # Utility helpers
    # ========================================================

    @classmethod
    def _contains_any(
        cls,
        lowered_query: str,
        patterns: tuple[str, ...],
    ) -> bool:
        return any(pattern in lowered_query for pattern in patterns)

    @classmethod
    def _extract_flight_reference(
        cls,
        text: str,
    ) -> Optional[str]:
        matches = cls.FLIGHT_REFERENCE_REGEX.findall(text.upper())
        if matches:
            return matches[-1]
        return None