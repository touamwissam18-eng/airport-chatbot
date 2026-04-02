from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

from app.core.constants import (
    DOMAIN_AIRPORT_NAVIGATION,
    DOMAIN_AIRPORT_SERVICE,
    DOMAIN_BAGGAGE_POLICY,
    DOMAIN_DOCUMENTATION,
    DOMAIN_FLIGHT,
    DOMAIN_SECURITY_POLICY,
    DOMAIN_SMALL_TALK,
    DOMAIN_UNKNOWN,
    INTENT_BAGGAGE_RULES,
    INTENT_CLARIFICATION,
    INTENT_DOCUMENT_REQUIREMENTS,
    INTENT_FIND_LOCATION,
    INTENT_FIND_SERVICE,
    INTENT_FLIGHT_DELAY,
    INTENT_FLIGHT_GATE,
    INTENT_FLIGHT_STATUS,
    INTENT_FLIGHT_TERMINAL,
    INTENT_FLIGHT_TIME,
    INTENT_GREETING,
    INTENT_LIQUID_RULES,
    INTENT_PROHIBITED_ITEMS,
    INTENT_SMALL_TALK,
    INTENT_THANKS,
    INTENT_UNKNOWN,
)
from app.core.exceptions import InvalidFieldValueError, IntentClassificationError
from app.step1.conversation_rewriter import ConversationRewritingDiagnostics
from app.step1.query_profiler import QueryProfilingDiagnostics
from app.step1.schemas import (
    QueryProfile,
    RewrittenQueries,
    SemanticUnderstanding,
    Step1Input,
)


@dataclass(slots=True, frozen=True)
class IntentClassificationDiagnostics:
    text_used_for_classification: str
    domain_scores: dict[str, float]
    intent_scores: dict[str, float]
    matched_rules: list[str] = field(default_factory=list)
    selected_domain: str = DOMAIN_UNKNOWN
    selected_intent: str = INTENT_UNKNOWN
    confidence_score: float = 0.0


class IntentClassifier:
    """
    Corrected intent classifier.

    Main fixes:
    - liquid/security signals must outrank generic baggage-only signals
    - navigation phrasing like 'where is ...' must favor airport_navigation
      over airport_service when both are activated
    """

    STAGE_NAME: Final[str] = "intent_classification"

    FLIGHT_PATTERNS: Final[tuple[str, ...]] = (
        "vol",
        "flight",
        "arrival",
        "departure",
        "arrive",
        "depart",
        "retard",
        "delay",
        "boarding",
    )

    GATE_PATTERNS: Final[tuple[str, ...]] = (
        "porte",
        "gate",
        "boarding gate",
    )

    TERMINAL_PATTERNS: Final[tuple[str, ...]] = (
        "terminal",
        "term",
        "t1",
        "t2",
        "t3",
    )

    FLIGHT_STATUS_PATTERNS: Final[tuple[str, ...]] = (
        "statut",
        "status",
        "retard",
        "delay",
        "annulé",
        "cancelled",
        "arrival",
        "departure",
        "arrive",
        "depart",
    )

    FLIGHT_TIME_PATTERNS: Final[tuple[str, ...]] = (
        "quand",
        "when",
        "heure",
        "time",
        "arrival time",
        "departure time",
    )

    BAGGAGE_PATTERNS: Final[tuple[str, ...]] = (
        "bagage",
        "baggage",
        "cabine",
        "cabin bag",
        "checked baggage",
        "franchise bagage",
        "carry-on",
        "carry on",
        "soute",
    )

    LIQUID_PATTERNS: Final[tuple[str, ...]] = (
        "liquide",
        "liquides",
        "liquid",
        "liquids",
        "100ml",
        "100 ml",
        "parfum",
        "perfume",
        "gel",
        "shampoo",
    )

    PROHIBITED_ITEM_PATTERNS: Final[tuple[str, ...]] = (
        "interdit",
        "interdits",
        "forbidden",
        "prohibited",
        "autorisé",
        "allowed",
        "not allowed",
        "couteau",
        "knife",
        "briquet",
        "lighter",
    )

    DOCUMENT_PATTERNS: Final[tuple[str, ...]] = (
        "document",
        "documents",
        "passport",
        "passeport",
        "visa",
        "boarding pass",
        "carte d'embarquement",
        "pièce d'identité",
        "identity card",
    )

    SERVICE_PATTERNS: Final[tuple[str, ...]] = (
        "wifi",
        "pharmacy",
        "pharmacie",
        "restaurant",
        "cafe",
        "café",
        "atm",
        "currency exchange",
        "change",
        "lounge",
        "duty free",
        "information desk",
        "prayer room",
        "salle de prière",
    )

    LOCATION_PATTERNS: Final[tuple[str, ...]] = (
        "où",
        "where",
        "location",
        "localisation",
        "trouver",
        "find",
        "se trouve",
        "how to go",
        "comment aller",
        "direction",
        "way",
        "salle de prière",
        "prayer room",
        "toilets",
        "parking",
        "gate",
        "terminal",
        "pharmacie",
        "pharmacy",
    )

    GREETING_PATTERNS: Final[tuple[str, ...]] = (
        "bonjour",
        "salut",
        "hello",
        "hi",
        "salam",
        "السلام",
    )

    THANKS_PATTERNS: Final[tuple[str, ...]] = (
        "merci",
        "thanks",
        "thank you",
        "choukran",
        "شكرا",
    )

    @classmethod
    def classify(
        cls,
        step_input: Step1Input,
        query_profile: QueryProfile,
        rewritten_queries: RewrittenQueries,
        profiling_diagnostics: QueryProfilingDiagnostics | None = None,
        rewriting_diagnostics: ConversationRewritingDiagnostics | None = None,
    ) -> tuple[SemanticUnderstanding, IntentClassificationDiagnostics]:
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

        if not isinstance(rewritten_queries, RewrittenQueries):
            raise InvalidFieldValueError(
                field_name="rewritten_queries",
                field_value=rewritten_queries,
                expected="RewrittenQueries",
                stage=cls.STAGE_NAME,
            )

        text_for_classification = rewritten_queries.standalone_query.strip()
        if not text_for_classification:
            raise IntentClassificationError(
                "Standalone query is empty and cannot be classified.",
                stage=cls.STAGE_NAME,
            )

        lowered = text_for_classification.lower()

        domain_scores: dict[str, float] = {
            DOMAIN_FLIGHT: 0.0,
            DOMAIN_DOCUMENTATION: 0.0,
            DOMAIN_AIRPORT_NAVIGATION: 0.0,
            DOMAIN_AIRPORT_SERVICE: 0.0,
            DOMAIN_SMALL_TALK: 0.0,
            DOMAIN_SECURITY_POLICY: 0.0,
            DOMAIN_BAGGAGE_POLICY: 0.0,
            DOMAIN_UNKNOWN: 0.0,
        }

        intent_scores: dict[str, float] = {
            INTENT_FLIGHT_STATUS: 0.0,
            INTENT_FLIGHT_GATE: 0.0,
            INTENT_FLIGHT_TERMINAL: 0.0,
            INTENT_FLIGHT_DELAY: 0.0,
            INTENT_FLIGHT_TIME: 0.0,
            INTENT_BAGGAGE_RULES: 0.0,
            INTENT_PROHIBITED_ITEMS: 0.0,
            INTENT_LIQUID_RULES: 0.0,
            INTENT_DOCUMENT_REQUIREMENTS: 0.0,
            INTENT_FIND_SERVICE: 0.0,
            INTENT_FIND_LOCATION: 0.0,
            INTENT_SMALL_TALK: 0.0,
            INTENT_GREETING: 0.0,
            INTENT_THANKS: 0.0,
            INTENT_CLARIFICATION: 0.0,
            INTENT_UNKNOWN: 0.0,
        }

        matched_rules: list[str] = []

        if cls._contains_any(lowered, cls.GREETING_PATTERNS):
            domain_scores[DOMAIN_SMALL_TALK] += 0.80
            intent_scores[INTENT_GREETING] += 0.90
            matched_rules.append("greeting_pattern_detected")

        if cls._contains_any(lowered, cls.THANKS_PATTERNS):
            domain_scores[DOMAIN_SMALL_TALK] += 0.70
            intent_scores[INTENT_THANKS] += 0.90
            matched_rules.append("thanks_pattern_detected")

        if query_profile.is_conversational:
            domain_scores[DOMAIN_SMALL_TALK] += 0.15
            intent_scores[INTENT_SMALL_TALK] += 0.15
            matched_rules.append("conversational_profile_signal")

        if cls._contains_any(lowered, cls.FLIGHT_PATTERNS) or cls._contains_flight_code(lowered):
            domain_scores[DOMAIN_FLIGHT] += 0.60
            matched_rules.append("flight_domain_signal")

        if cls._contains_any(lowered, cls.GATE_PATTERNS):
            domain_scores[DOMAIN_FLIGHT] += 0.15
            intent_scores[INTENT_FLIGHT_GATE] += 0.80
            matched_rules.append("gate_intent_signal")

        if cls._contains_any(lowered, cls.TERMINAL_PATTERNS):
            domain_scores[DOMAIN_FLIGHT] += 0.10
            domain_scores[DOMAIN_AIRPORT_NAVIGATION] += 0.10
            intent_scores[INTENT_FLIGHT_TERMINAL] += 0.75
            matched_rules.append("terminal_intent_signal")

        if cls._contains_any(lowered, cls.FLIGHT_STATUS_PATTERNS):
            intent_scores[INTENT_FLIGHT_STATUS] += 0.65
            matched_rules.append("flight_status_signal")

        if "retard" in lowered or "delay" in lowered:
            intent_scores[INTENT_FLIGHT_DELAY] += 0.85
            matched_rules.append("flight_delay_signal")

        if cls._contains_any(lowered, cls.FLIGHT_TIME_PATTERNS):
            intent_scores[INTENT_FLIGHT_TIME] += 0.65
            matched_rules.append("flight_time_signal")

        if cls._contains_any(lowered, cls.LIQUID_PATTERNS):
            domain_scores[DOMAIN_SECURITY_POLICY] += 0.85
            domain_scores[DOMAIN_BAGGAGE_POLICY] += 0.10
            intent_scores[INTENT_LIQUID_RULES] += 0.95
            matched_rules.append("liquid_rules_signal")

        if cls._contains_any(lowered, cls.BAGGAGE_PATTERNS):
            domain_scores[DOMAIN_BAGGAGE_POLICY] += 0.60
            intent_scores[INTENT_BAGGAGE_RULES] += 0.75
            matched_rules.append("baggage_policy_signal")

        if cls._contains_any(lowered, cls.PROHIBITED_ITEM_PATTERNS):
            domain_scores[DOMAIN_SECURITY_POLICY] += 0.75
            intent_scores[INTENT_PROHIBITED_ITEMS] += 0.85
            matched_rules.append("prohibited_items_signal")

        if cls._contains_any(lowered, cls.DOCUMENT_PATTERNS):
            domain_scores[DOMAIN_DOCUMENTATION] += 0.80
            intent_scores[INTENT_DOCUMENT_REQUIREMENTS] += 0.85
            matched_rules.append("document_requirements_signal")

        has_service_signal = cls._contains_any(lowered, cls.SERVICE_PATTERNS)
        has_location_signal = cls._contains_any(lowered, cls.LOCATION_PATTERNS)

        if has_service_signal:
            domain_scores[DOMAIN_AIRPORT_SERVICE] += 0.80
            intent_scores[INTENT_FIND_SERVICE] += 0.80
            matched_rules.append("airport_service_signal")

        if has_location_signal:
            domain_scores[DOMAIN_AIRPORT_NAVIGATION] += 0.70
            intent_scores[INTENT_FIND_LOCATION] += 0.75
            matched_rules.append("location_navigation_signal")

        # FIX: explicit location phrasing should favor navigation over service
        if has_service_signal and has_location_signal:
            domain_scores[DOMAIN_AIRPORT_NAVIGATION] += 0.20
            intent_scores[INTENT_FIND_LOCATION] += 0.10
            matched_rules.append("location_over_service_priority")

        if query_profile.is_context_dependent:
            intent_scores[INTENT_CLARIFICATION] += 0.10
            matched_rules.append("context_dependency_signal")

        if query_profile.is_short_query:
            domain_scores[DOMAIN_UNKNOWN] += 0.05
            matched_rules.append("short_query_uncertainty_signal")

        if profiling_diagnostics is not None:
            if profiling_diagnostics.complexity_score >= 0.60:
                domain_scores[DOMAIN_DOCUMENTATION] += 0.08
                matched_rules.append("high_complexity_documentation_bias")

            if profiling_diagnostics.conversational_score >= 0.70:
                domain_scores[DOMAIN_SMALL_TALK] += 0.08
                matched_rules.append("profiling_smalltalk_bias")

        if rewriting_diagnostics is not None and rewriting_diagnostics.used_context:
            matched_rules.append("context_used_by_rewriter")

        if intent_scores[INTENT_FLIGHT_GATE] > 0:
            domain_scores[DOMAIN_FLIGHT] += 0.15

        if intent_scores[INTENT_FLIGHT_TERMINAL] > 0:
            domain_scores[DOMAIN_FLIGHT] += 0.10

        if intent_scores[INTENT_FLIGHT_STATUS] > 0:
            domain_scores[DOMAIN_FLIGHT] += 0.10

        if intent_scores[INTENT_FLIGHT_DELAY] > 0:
            domain_scores[DOMAIN_FLIGHT] += 0.15

        if intent_scores[INTENT_FLIGHT_TIME] > 0:
            domain_scores[DOMAIN_FLIGHT] += 0.10

        if intent_scores[INTENT_BAGGAGE_RULES] > 0:
            domain_scores[DOMAIN_BAGGAGE_POLICY] += 0.10

        if intent_scores[INTENT_LIQUID_RULES] > 0:
            domain_scores[DOMAIN_SECURITY_POLICY] += 0.20

        if intent_scores[INTENT_PROHIBITED_ITEMS] > 0:
            domain_scores[DOMAIN_SECURITY_POLICY] += 0.10

        if intent_scores[INTENT_DOCUMENT_REQUIREMENTS] > 0:
            domain_scores[DOMAIN_DOCUMENTATION] += 0.10

        if intent_scores[INTENT_FIND_SERVICE] > 0:
            domain_scores[DOMAIN_AIRPORT_SERVICE] += 0.10

        if intent_scores[INTENT_FIND_LOCATION] > 0:
            domain_scores[DOMAIN_AIRPORT_NAVIGATION] += 0.10

        selected_domain = cls._select_best_label(domain_scores, default=DOMAIN_UNKNOWN)
        selected_intent = cls._select_best_label(intent_scores, default=INTENT_UNKNOWN)

        confidence_score = cls._compute_confidence(
            selected_domain=selected_domain,
            selected_intent=selected_intent,
            domain_scores=domain_scores,
            intent_scores=intent_scores,
            query_profile=query_profile,
        )

        if selected_domain == DOMAIN_UNKNOWN and selected_intent == INTENT_UNKNOWN:
            matched_rules.append("unknown_fallback")

        semantic_understanding = SemanticUnderstanding(
            domain=selected_domain,
            intent=selected_intent,
            intent_confidence=confidence_score,
            sub_intents=cls._derive_sub_intents(intent_scores, selected_intent),
        )

        diagnostics = IntentClassificationDiagnostics(
            text_used_for_classification=text_for_classification,
            domain_scores=domain_scores,
            intent_scores=intent_scores,
            matched_rules=matched_rules,
            selected_domain=selected_domain,
            selected_intent=selected_intent,
            confidence_score=confidence_score,
        )

        return semantic_understanding, diagnostics

    @classmethod
    def _contains_any(
        cls,
        lowered_text: str,
        patterns: tuple[str, ...],
    ) -> bool:
        return any(pattern in lowered_text for pattern in patterns)

    @classmethod
    def _contains_flight_code(
        cls,
        lowered_text: str,
    ) -> bool:
        tokens = lowered_text.upper().split()
        for token in tokens:
            token = token.strip(".,:;!?")
            if 4 <= len(token) <= 6:
                prefix = token[:2]
                suffix = token[2:]
                if prefix.isalpha() and suffix.isdigit():
                    return True
        return False

    @classmethod
    def _select_best_label(
        cls,
        scores: dict[str, float],
        *,
        default: str,
    ) -> str:
        if not scores:
            return default

        best_label = default
        best_score = -1.0

        for label, score in scores.items():
            if score > best_score:
                best_label = label
                best_score = score

        if best_score <= 0.0:
            return default

        return best_label

    @classmethod
    def _compute_confidence(
        cls,
        *,
        selected_domain: str,
        selected_intent: str,
        domain_scores: dict[str, float],
        intent_scores: dict[str, float],
        query_profile: QueryProfile,
    ) -> float:
        domain_score = domain_scores.get(selected_domain, 0.0)
        intent_score = intent_scores.get(selected_intent, 0.0)

        confidence = 0.0
        confidence += min(domain_score, 1.0) * 0.35
        confidence += min(intent_score, 1.0) * 0.55

        if not query_profile.has_noise:
            confidence += 0.05

        if not query_profile.is_context_dependent:
            confidence += 0.03

        if query_profile.is_short_query and intent_score < 0.60:
            confidence -= 0.05

        return max(0.0, min(confidence, 1.0))

    @classmethod
    def _derive_sub_intents(
        cls,
        intent_scores: dict[str, float],
        selected_intent: str,
    ) -> list[str]:
        sub_intents: list[str] = []

        for intent, score in intent_scores.items():
            if intent == selected_intent:
                continue
            if score >= 0.40:
                sub_intents.append(intent)

        return sub_intents[:3]