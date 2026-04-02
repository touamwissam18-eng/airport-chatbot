from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

from app.core.constants import (
    CLARIFICATION_CONTEXT_REQUIRED,
    CLARIFICATION_MISSING_FLIGHT_NUMBER,
    CLARIFICATION_MISSING_SERVICE_NAME,
    CLARIFICATION_REQUIRED_THRESHOLD,
    DOMAIN_AIRPORT_NAVIGATION,
    DOMAIN_AIRPORT_SERVICE,
    DOMAIN_BAGGAGE_POLICY,
    DOMAIN_DOCUMENTATION,
    DOMAIN_FLIGHT,
    DOMAIN_SECURITY_POLICY,
    HIGH_COMPLETENESS_THRESHOLD,
    HIGH_INTENT_CONFIDENCE,
    INTENT_DOCUMENT_REQUIREMENTS,
    INTENT_FIND_LOCATION,
    INTENT_FIND_SERVICE,
    INTENT_FLIGHT_DELAY,
    INTENT_FLIGHT_GATE,
    INTENT_FLIGHT_STATUS,
    INTENT_FLIGHT_TERMINAL,
    INTENT_FLIGHT_TIME,
    INTENT_LIQUID_RULES,
    INTENT_PROHIBITED_ITEMS,
)
from app.core.exceptions import (
    InvalidFieldValueError,
)
from app.step1.entity_extractor import EntityExtractionDiagnostics
from app.step1.intent_classifier import IntentClassificationDiagnostics
from app.step1.query_profiler import QueryProfilingDiagnostics
from app.step1.schemas import (
    AmbiguityAssessment,
    ExtractedEntities,
    QueryProfile,
    SemanticUnderstanding,
    Step1Input,
)


@dataclass(slots=True, frozen=True)
class AmbiguityAnalysisDiagnostics:
    ambiguity_score: float
    completeness_score: float
    clarification_needed: bool
    missing_fields: list[str]
    clarification_keys: list[str]
    reasons: list[str] = field(default_factory=list)
    api_ready: bool = False
    rag_ready: bool = False
    hybrid_ready: bool = False


class AmbiguityAnalyzer:
    """
    Ambiguity and completeness analyzer.

    Corrected behavior:
    - informational domains (documentation / security / baggage) should not
      trigger clarification too aggressively
    - service/navigation should not clarify when service is already extracted
    """

    STAGE_NAME: Final[str] = "ambiguity_analysis"

    FLIGHT_INTENTS_REQUIRING_FLIGHT_NUMBER: Final[tuple[str, ...]] = (
        INTENT_FLIGHT_GATE,
        INTENT_FLIGHT_TERMINAL,
        INTENT_FLIGHT_STATUS,
        INTENT_FLIGHT_DELAY,
        INTENT_FLIGHT_TIME,
    )

    DOCUMENT_INTENTS_REQUIRING_TOPIC_ONLY: Final[tuple[str, ...]] = (
        INTENT_DOCUMENT_REQUIREMENTS,
        INTENT_LIQUID_RULES,
        INTENT_PROHIBITED_ITEMS,
    )

    SERVICE_INTENTS: Final[tuple[str, ...]] = (
        INTENT_FIND_SERVICE,
        INTENT_FIND_LOCATION,
    )

    @classmethod
    def analyze(
        cls,
        step_input: Step1Input,
        query_profile: QueryProfile,
        semantic_understanding: SemanticUnderstanding,
        entities: ExtractedEntities,
        profiling_diagnostics: QueryProfilingDiagnostics | None = None,
        intent_diagnostics: IntentClassificationDiagnostics | None = None,
        entity_diagnostics: EntityExtractionDiagnostics | None = None,
    ) -> tuple[AmbiguityAssessment, AmbiguityAnalysisDiagnostics]:
        cls._validate_inputs(
            step_input=step_input,
            query_profile=query_profile,
            semantic_understanding=semantic_understanding,
            entities=entities,
        )

        reasons: list[str] = []
        missing_fields: list[str] = []
        clarification_keys: list[str] = []

        ambiguity_score = 0.0
        completeness_score = 0.0

        domain = semantic_understanding.domain
        intent = semantic_understanding.intent
        intent_confidence = semantic_understanding.intent_confidence

        if intent_confidence >= HIGH_INTENT_CONFIDENCE:
            completeness_score += 0.25
            reasons.append("High intent confidence increased completeness.")
        else:
            ambiguity_score += 0.20
            reasons.append("Intent confidence below high threshold increased ambiguity.")

        if query_profile.is_context_dependent:
            ambiguity_score += 0.20
            reasons.append("Context dependency increased ambiguity.")

        if query_profile.is_short_query:
            ambiguity_score += 0.10
            reasons.append("Short query slightly increased ambiguity.")

        if query_profile.has_noise:
            ambiguity_score += 0.10
            reasons.append("Detected noise slightly increased ambiguity.")
        else:
            completeness_score += 0.05
            reasons.append("Low noise slightly increased completeness.")

        (
            domain_completeness,
            domain_ambiguity,
            domain_missing_fields,
            domain_clarification_keys,
            domain_reasons,
        ) = cls._evaluate_domain_specific_requirements(
            domain=domain,
            intent=intent,
            entities=entities,
        )

        completeness_score += domain_completeness
        ambiguity_score += domain_ambiguity
        missing_fields.extend(domain_missing_fields)
        clarification_keys.extend(domain_clarification_keys)
        reasons.extend(domain_reasons)

        extracted_entity_count = len(entities.to_flat_dict())

        if extracted_entity_count >= 2:
            completeness_score += 0.20
            reasons.append("Multiple extracted entities increased completeness.")
        elif extracted_entity_count == 1:
            completeness_score += 0.10
            reasons.append("Single extracted entity slightly increased completeness.")
        else:
            ambiguity_score += 0.10
            reasons.append("No extracted entities slightly increased ambiguity.")

        if profiling_diagnostics is not None:
            if profiling_diagnostics.contextual_score >= 0.70:
                ambiguity_score += 0.10
                reasons.append("High contextual score increased ambiguity.")

            if profiling_diagnostics.complexity_score >= 0.60:
                ambiguity_score += 0.05
                reasons.append("High complexity slightly increased ambiguity.")

        if intent_diagnostics is not None:
            top_intent_score = intent_diagnostics.intent_scores.get(intent, 0.0)
            if top_intent_score >= 0.75:
                completeness_score += 0.10
                reasons.append("Strong intent rule evidence increased completeness.")
            elif top_intent_score <= 0.25:
                ambiguity_score += 0.10
                reasons.append("Weak intent rule evidence increased ambiguity.")

        if entity_diagnostics is not None and entity_diagnostics.missing_fields:
            ambiguity_score += 0.10
            reasons.append("Entity diagnostics reported missing fields.")
            for field_name in entity_diagnostics.missing_fields:
                if field_name not in missing_fields:
                    missing_fields.append(field_name)

        ambiguity_score = max(0.0, min(ambiguity_score, 1.0))
        completeness_score = max(0.0, min(completeness_score, 1.0))

        clarification_needed = cls._decide_clarification_needed(
            domain=domain,
            intent=intent,
            intent_confidence=intent_confidence,
            completeness_score=completeness_score,
            ambiguity_score=ambiguity_score,
            missing_fields=missing_fields,
            entities=entities,
            reasons=reasons,
        )

        api_ready = cls._is_api_ready(
            domain=domain,
            intent=intent,
            entities=entities,
            clarification_needed=clarification_needed,
        )

        rag_ready = cls._is_rag_ready(
            domain=domain,
            clarification_needed=clarification_needed,
        )

        hybrid_ready = cls._is_hybrid_ready(
            domain=domain,
            completeness_score=completeness_score,
            clarification_needed=clarification_needed,
        )

        assessment = AmbiguityAssessment(
            ambiguity_score=ambiguity_score,
            completeness_score=completeness_score,
            clarification_needed=clarification_needed,
            missing_fields=missing_fields,
            reasons=reasons,
        )

        diagnostics = AmbiguityAnalysisDiagnostics(
            ambiguity_score=ambiguity_score,
            completeness_score=completeness_score,
            clarification_needed=clarification_needed,
            missing_fields=missing_fields,
            clarification_keys=clarification_keys,
            reasons=reasons,
            api_ready=api_ready,
            rag_ready=rag_ready,
            hybrid_ready=hybrid_ready,
        )

        return assessment, diagnostics

    @classmethod
    def _validate_inputs(
        cls,
        *,
        step_input: Step1Input,
        query_profile: QueryProfile,
        semantic_understanding: SemanticUnderstanding,
        entities: ExtractedEntities,
    ) -> None:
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

        if not isinstance(semantic_understanding, SemanticUnderstanding):
            raise InvalidFieldValueError(
                field_name="semantic_understanding",
                field_value=semantic_understanding,
                expected="SemanticUnderstanding",
                stage=cls.STAGE_NAME,
            )

        if not isinstance(entities, ExtractedEntities):
            raise InvalidFieldValueError(
                field_name="entities",
                field_value=entities,
                expected="ExtractedEntities",
                stage=cls.STAGE_NAME,
            )

    @classmethod
    def _evaluate_domain_specific_requirements(
        cls,
        *,
        domain: str,
        intent: str,
        entities: ExtractedEntities,
    ) -> tuple[float, float, list[str], list[str], list[str]]:
        completeness = 0.0
        ambiguity = 0.0
        missing_fields: list[str] = []
        clarification_keys: list[str] = []
        reasons: list[str] = []

        if domain == DOMAIN_FLIGHT:
            if intent in cls.FLIGHT_INTENTS_REQUIRING_FLIGHT_NUMBER:
                if entities.flight_number:
                    completeness += 0.40
                    reasons.append("Flight intent with flight number increased completeness.")
                else:
                    ambiguity += 0.35
                    missing_fields.append("flight_number")
                    clarification_keys.append(CLARIFICATION_MISSING_FLIGHT_NUMBER)
                    reasons.append("Flight intent missing flight number increased ambiguity.")

            if entities.date:
                completeness += 0.10
                reasons.append("Date entity slightly increased completeness for flight request.")

            if entities.airline:
                completeness += 0.05
                reasons.append("Airline entity slightly increased completeness for flight request.")

        elif domain in (
            DOMAIN_DOCUMENTATION,
            DOMAIN_SECURITY_POLICY,
            DOMAIN_BAGGAGE_POLICY,
        ):
            if intent in cls.DOCUMENT_INTENTS_REQUIRING_TOPIC_ONLY:
                completeness += 0.45
                reasons.append("Documentation/security topic is sufficiently explicit.")

            if entities.baggage_type:
                completeness += 0.10
                reasons.append("Baggage type increased completeness for policy request.")

            if entities.document_type:
                completeness += 0.10
                reasons.append("Document type increased completeness for documentation request.")

        elif domain in (
            DOMAIN_AIRPORT_SERVICE,
            DOMAIN_AIRPORT_NAVIGATION,
        ):
            if intent in cls.SERVICE_INTENTS:
                if entities.service:
                    completeness += 0.40
                    reasons.append("Service entity increased completeness for service/navigation request.")
                else:
                    ambiguity += 0.25
                    missing_fields.append("service")
                    clarification_keys.append(CLARIFICATION_MISSING_SERVICE_NAME)
                    reasons.append("Service/navigation request missing service entity.")

        else:
            ambiguity += 0.25
            clarification_keys.append(CLARIFICATION_CONTEXT_REQUIRED)
            reasons.append("Unknown domain increased ambiguity.")

        return completeness, ambiguity, missing_fields, clarification_keys, reasons

    @classmethod
    def _decide_clarification_needed(
        cls,
        *,
        domain: str,
        intent: str,
        intent_confidence: float,
        completeness_score: float,
        ambiguity_score: float,
        missing_fields: list[str],
        entities: ExtractedEntities,
        reasons: list[str],
    ) -> bool:
        # Hard block only when critical fields are really missing
        if missing_fields:
            reasons.append("Missing critical fields triggered clarification.")
            return True

        # Informational domains should not be over-blocked
        if domain in {
            DOMAIN_DOCUMENTATION,
            DOMAIN_SECURITY_POLICY,
            DOMAIN_BAGGAGE_POLICY,
        }:
            reasons.append("Informational domain bypassed aggressive clarification.")
            return False

        # Service/navigation becomes answerable when service is present
        if domain in {
            DOMAIN_AIRPORT_SERVICE,
            DOMAIN_AIRPORT_NAVIGATION,
        } and entities.service:
            reasons.append("Service/navigation request with explicit service bypassed clarification.")
            return False

        # Flight remains strict
        if domain == DOMAIN_FLIGHT:
            return (
                ambiguity_score >= CLARIFICATION_REQUIRED_THRESHOLD
                or completeness_score < HIGH_COMPLETENESS_THRESHOLD
            )

        return (
            ambiguity_score >= CLARIFICATION_REQUIRED_THRESHOLD
            or completeness_score < HIGH_COMPLETENESS_THRESHOLD
        )

    @classmethod
    def _is_api_ready(
        cls,
        *,
        domain: str,
        intent: str,
        entities: ExtractedEntities,
        clarification_needed: bool,
    ) -> bool:
        if clarification_needed:
            return False

        if domain != DOMAIN_FLIGHT:
            return False

        if intent in cls.FLIGHT_INTENTS_REQUIRING_FLIGHT_NUMBER:
            return entities.flight_number is not None

        return False

    @classmethod
    def _is_rag_ready(
        cls,
        *,
        domain: str,
        clarification_needed: bool,
    ) -> bool:
        if clarification_needed:
            return False

        return domain in {
            DOMAIN_DOCUMENTATION,
            DOMAIN_SECURITY_POLICY,
            DOMAIN_BAGGAGE_POLICY,
            DOMAIN_AIRPORT_SERVICE,
            DOMAIN_AIRPORT_NAVIGATION,
        }

    @classmethod
    def _is_hybrid_ready(
        cls,
        *,
        domain: str,
        completeness_score: float,
        clarification_needed: bool,
    ) -> bool:
        if clarification_needed:
            return False

        return (
            domain in {
                DOMAIN_DOCUMENTATION,
                DOMAIN_SECURITY_POLICY,
                DOMAIN_BAGGAGE_POLICY,
            }
            and completeness_score >= 0.50
        )