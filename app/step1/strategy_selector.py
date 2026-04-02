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
    STRATEGY_CLARIFICATION,
    STRATEGY_DIRECT_API,
    STRATEGY_DIRECT_RAG,
    STRATEGY_FALLBACK,
    STRATEGY_HYBRID_SEARCH,
    STRATEGY_HYDE,
    STRATEGY_QUERY2DOC,
    STRATEGY_RAG_FUSION,
)
from app.core.exceptions import (
    InvalidFieldValueError,
    StrategySelectionError,
)
from app.step1.ambiguity_analyzer import AmbiguityAnalysisDiagnostics
from app.step1.entity_extractor import EntityExtractionDiagnostics
from app.step1.intent_classifier import IntentClassificationDiagnostics
from app.step1.query_profiler import QueryProfilingDiagnostics
from app.step1.schemas import (
    AmbiguityAssessment,
    ExtractedEntities,
    QueryProfile,
    RetrievalPlan,
    SemanticUnderstanding,
    Step1Input,
)


# ============================================================
# Diagnostics schema
# ============================================================

@dataclass(slots=True, frozen=True)
class StrategySelectionDiagnostics:
    selected_strategy: str
    fallback_strategy: str
    strategy_scores: dict[str, float]
    reasons: list[str] = field(default_factory=list)
    api_candidate: bool = False
    rag_candidate: bool = False
    hybrid_candidate: bool = False
    query2doc_candidate: bool = False
    hyde_candidate: bool = False
    rag_fusion_candidate: bool = False


# ============================================================
# Strategy selector
# ============================================================

class StrategySelector:
    """
    Advanced retrieval strategy selector.

    Decides which downstream strategy should be used after Step 1:
    - clarification
    - direct API
    - direct RAG
    - hybrid search
    - Query2doc
    - HyDE
    - RAG Fusion
    - fallback

    Conservative principle:
    if ambiguity is too high, prefer clarification.
    """

    STAGE_NAME: Final[str] = "strategy_selection"

    FLIGHT_API_INTENTS: Final[tuple[str, ...]] = (
        INTENT_FLIGHT_GATE,
        INTENT_FLIGHT_TERMINAL,
        INTENT_FLIGHT_STATUS,
        INTENT_FLIGHT_DELAY,
        INTENT_FLIGHT_TIME,
    )

    DOCUMENT_INTENTS: Final[tuple[str, ...]] = (
        INTENT_DOCUMENT_REQUIREMENTS,
        INTENT_LIQUID_RULES,
        INTENT_PROHIBITED_ITEMS,
    )

    SERVICE_INTENTS: Final[tuple[str, ...]] = (
        INTENT_FIND_SERVICE,
        INTENT_FIND_LOCATION,
    )

    @classmethod
    def select(
        cls,
        step_input: Step1Input,
        query_profile: QueryProfile,
        semantic_understanding: SemanticUnderstanding,
        entities: ExtractedEntities,
        ambiguity_assessment: AmbiguityAssessment,
        ambiguity_diagnostics: AmbiguityAnalysisDiagnostics | None = None,
        profiling_diagnostics: QueryProfilingDiagnostics | None = None,
        intent_diagnostics: IntentClassificationDiagnostics | None = None,
        entity_diagnostics: EntityExtractionDiagnostics | None = None,
    ) -> tuple[RetrievalPlan, StrategySelectionDiagnostics]:
        cls._validate_inputs(
            step_input=step_input,
            query_profile=query_profile,
            semantic_understanding=semantic_understanding,
            entities=entities,
            ambiguity_assessment=ambiguity_assessment,
        )

        reasons: list[str] = []
        strategy_scores: dict[str, float] = {
            STRATEGY_CLARIFICATION: 0.0,
            STRATEGY_DIRECT_API: 0.0,
            STRATEGY_DIRECT_RAG: 0.0,
            STRATEGY_HYBRID_SEARCH: 0.0,
            STRATEGY_QUERY2DOC: 0.0,
            STRATEGY_HYDE: 0.0,
            STRATEGY_RAG_FUSION: 0.0,
            STRATEGY_FALLBACK: 0.0,
        }

        domain = semantic_understanding.domain
        intent = semantic_understanding.intent
        confidence = semantic_understanding.intent_confidence

        # ====================================================
        # 1. Hard clarification gate
        # ====================================================
        if ambiguity_assessment.clarification_needed:
            strategy_scores[STRATEGY_CLARIFICATION] += 1.0
            reasons.append("Clarification required by ambiguity analysis.")

            selected_strategy = STRATEGY_CLARIFICATION
            fallback_strategy = STRATEGY_FALLBACK

            retrieval_plan = RetrievalPlan(
                primary_strategy=selected_strategy,
                fallback_strategy=fallback_strategy,
                requires_clarification=True,
                clarification_keys=(
                    ambiguity_diagnostics.clarification_keys
                    if ambiguity_diagnostics is not None
                    else []
                ),
                api_ready=False,
                rag_ready=False,
                hybrid_ready=False,
                metadata={
                    "domain": domain,
                    "intent": intent,
                    "reason": "clarification_gate",
                },
            )

            diagnostics = StrategySelectionDiagnostics(
                selected_strategy=selected_strategy,
                fallback_strategy=fallback_strategy,
                strategy_scores=strategy_scores,
                reasons=reasons,
                api_candidate=False,
                rag_candidate=False,
                hybrid_candidate=False,
                query2doc_candidate=False,
                hyde_candidate=False,
                rag_fusion_candidate=False,
            )

            return retrieval_plan, diagnostics

        # ====================================================
        # 2. Initial candidate detection
        # ====================================================
        api_candidate = cls._is_api_candidate(
            domain=domain,
            intent=intent,
            entities=entities,
        )
        rag_candidate = cls._is_rag_candidate(
            domain=domain,
            intent=intent,
        )
        hybrid_candidate = cls._is_hybrid_candidate(
            domain=domain,
            intent=intent,
        )
        query2doc_candidate = cls._is_query2doc_candidate(
            query_profile=query_profile,
            domain=domain,
            intent=intent,
        )
        hyde_candidate = cls._is_hyde_candidate(
            query_profile=query_profile,
            domain=domain,
            intent=intent,
        )
        rag_fusion_candidate = cls._is_rag_fusion_candidate(
            query_profile=query_profile,
            domain=domain,
            intent=intent,
            profiling_diagnostics=profiling_diagnostics,
        )

        # ====================================================
        # 3. Score API strategy
        # ====================================================
        if api_candidate:
            strategy_scores[STRATEGY_DIRECT_API] += 0.85
            reasons.append("Flight intent with enough structured information supports direct API.")

            if entities.flight_number:
                strategy_scores[STRATEGY_DIRECT_API] += 0.10
                reasons.append("Flight number increased API readiness.")

            if entities.date:
                strategy_scores[STRATEGY_DIRECT_API] += 0.03
                reasons.append("Date slightly reinforced API strategy.")

        # ====================================================
        # 4. Score direct RAG strategy
        # ====================================================
        if rag_candidate:
            strategy_scores[STRATEGY_DIRECT_RAG] += 0.50
            reasons.append("Domain/intent supports document or knowledge retrieval.")

            if domain in (
                DOMAIN_AIRPORT_SERVICE,
                DOMAIN_AIRPORT_NAVIGATION,
            ):
                strategy_scores[STRATEGY_DIRECT_RAG] += 0.10
                reasons.append("Service/navigation request slightly favored direct RAG.")

        # ====================================================
        # 5. Score hybrid strategy
        # ====================================================
        if hybrid_candidate:
            strategy_scores[STRATEGY_HYBRID_SEARCH] += 0.55
            reasons.append("Intent/domain suitable for hybrid retrieval.")

            if not query_profile.is_short_query:
                strategy_scores[STRATEGY_HYBRID_SEARCH] += 0.05
                reasons.append("Non-short query slightly reinforced hybrid search.")

        # ====================================================
        # 6. Score Query2doc
        # ====================================================
        if query2doc_candidate:
            strategy_scores[STRATEGY_QUERY2DOC] += 0.55
            reasons.append("Lexically sparse or short documentation request favored Query2doc.")

            if query_profile.is_short_query:
                strategy_scores[STRATEGY_QUERY2DOC] += 0.10
                reasons.append("Short query increased Query2doc suitability.")

        # ====================================================
        # 7. Score HyDE
        # ====================================================
        if hyde_candidate:
            strategy_scores[STRATEGY_HYDE] += 0.58
            reasons.append("Semantic natural-language question favored HyDE.")

            if not query_profile.has_noise:
                strategy_scores[STRATEGY_HYDE] += 0.05
                reasons.append("Low-noise query slightly reinforced HyDE.")

        # ====================================================
        # 8. Score RAG Fusion
        # ====================================================
        if rag_fusion_candidate:
            strategy_scores[STRATEGY_RAG_FUSION] += 0.62
            reasons.append("Complex multi-aspect request favored RAG Fusion.")

            if profiling_diagnostics is not None and profiling_diagnostics.complexity_score >= 0.70:
                strategy_scores[STRATEGY_RAG_FUSION] += 0.10
                reasons.append("High complexity score strongly reinforced RAG Fusion.")

        # ====================================================
        # 9. Confidence-based adjustments
        # ====================================================
        if confidence >= 0.80:
            reasons.append("High semantic confidence reinforced selected strategy competition.")
        elif confidence < 0.45:
            strategy_scores[STRATEGY_FALLBACK] += 0.20
            reasons.append("Low semantic confidence increased fallback score.")

        # ====================================================
        # 10. Diagnostics-informed refinements
        # ====================================================
        if intent_diagnostics is not None:
            top_intent_score = intent_diagnostics.intent_scores.get(intent, 0.0)

            if top_intent_score >= 0.80:
                strategy_scores[STRATEGY_DIRECT_API] += 0.03 if api_candidate else 0.0
                strategy_scores[STRATEGY_DIRECT_RAG] += 0.03 if rag_candidate else 0.0
                strategy_scores[STRATEGY_HYBRID_SEARCH] += 0.03 if hybrid_candidate else 0.0
                reasons.append("Strong intent rule evidence slightly reinforced candidate strategies.")

        if entity_diagnostics is not None and entity_diagnostics.confidence_score >= 0.70:
            if api_candidate:
                strategy_scores[STRATEGY_DIRECT_API] += 0.05
                reasons.append("Strong entity extraction reinforced direct API.")
            if rag_candidate:
                strategy_scores[STRATEGY_DIRECT_RAG] += 0.03
                reasons.append("Strong entity extraction slightly reinforced direct RAG.")

        # ====================================================
        # 11. Select best strategy
        # ====================================================
        selected_strategy = cls._select_best_strategy(strategy_scores)

        if selected_strategy == STRATEGY_FALLBACK and rag_candidate:
            fallback_strategy = STRATEGY_DIRECT_RAG
        elif selected_strategy == STRATEGY_DIRECT_API:
            fallback_strategy = STRATEGY_HYBRID_SEARCH if hybrid_candidate else STRATEGY_FALLBACK
        elif selected_strategy in (
            STRATEGY_DIRECT_RAG,
            STRATEGY_HYBRID_SEARCH,
            STRATEGY_QUERY2DOC,
            STRATEGY_HYDE,
            STRATEGY_RAG_FUSION,
        ):
            fallback_strategy = STRATEGY_FALLBACK
        else:
            fallback_strategy = STRATEGY_FALLBACK

        # ====================================================
        # 12. Readiness flags
        # ====================================================
        api_ready = api_candidate and selected_strategy == STRATEGY_DIRECT_API
        rag_ready = rag_candidate and selected_strategy in (
            STRATEGY_DIRECT_RAG,
            STRATEGY_QUERY2DOC,
            STRATEGY_HYDE,
            STRATEGY_RAG_FUSION,
        )
        hybrid_ready = hybrid_candidate and selected_strategy == STRATEGY_HYBRID_SEARCH

        retrieval_plan = RetrievalPlan(
            primary_strategy=selected_strategy,
            fallback_strategy=fallback_strategy,
            requires_clarification=False,
            clarification_keys=[],
            api_ready=api_ready,
            rag_ready=rag_ready,
            hybrid_ready=hybrid_ready,
            metadata={
                "domain": domain,
                "intent": intent,
                "intent_confidence": confidence,
                "completeness_score": ambiguity_assessment.completeness_score,
                "ambiguity_score": ambiguity_assessment.ambiguity_score,
            },
        )

        diagnostics = StrategySelectionDiagnostics(
            selected_strategy=selected_strategy,
            fallback_strategy=fallback_strategy,
            strategy_scores=strategy_scores,
            reasons=reasons,
            api_candidate=api_candidate,
            rag_candidate=rag_candidate,
            hybrid_candidate=hybrid_candidate,
            query2doc_candidate=query2doc_candidate,
            hyde_candidate=hyde_candidate,
            rag_fusion_candidate=rag_fusion_candidate,
        )

        return retrieval_plan, diagnostics

    # ============================================================
    # Validation
    # ============================================================

    @classmethod
    def _validate_inputs(
        cls,
        *,
        step_input: Step1Input,
        query_profile: QueryProfile,
        semantic_understanding: SemanticUnderstanding,
        entities: ExtractedEntities,
        ambiguity_assessment: AmbiguityAssessment,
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

        if not isinstance(ambiguity_assessment, AmbiguityAssessment):
            raise InvalidFieldValueError(
                field_name="ambiguity_assessment",
                field_value=ambiguity_assessment,
                expected="AmbiguityAssessment",
                stage=cls.STAGE_NAME,
            )

    # ============================================================
    # Candidate detection
    # ============================================================

    @classmethod
    def _is_api_candidate(
        cls,
        *,
        domain: str,
        intent: str,
        entities: ExtractedEntities,
    ) -> bool:
        if domain != DOMAIN_FLIGHT:
            return False

        if intent not in cls.FLIGHT_API_INTENTS:
            return False

        return entities.flight_number is not None

    @classmethod
    def _is_rag_candidate(
        cls,
        *,
        domain: str,
        intent: str,
    ) -> bool:
        if domain in (
            DOMAIN_DOCUMENTATION,
            DOMAIN_SECURITY_POLICY,
            DOMAIN_BAGGAGE_POLICY,
            DOMAIN_AIRPORT_SERVICE,
            DOMAIN_AIRPORT_NAVIGATION,
        ):
            return True

        return False

    @classmethod
    def _is_hybrid_candidate(
        cls,
        *,
        domain: str,
        intent: str,
    ) -> bool:
        if domain in (
            DOMAIN_DOCUMENTATION,
            DOMAIN_SECURITY_POLICY,
            DOMAIN_BAGGAGE_POLICY,
        ):
            return True

        return False

    @classmethod
    def _is_query2doc_candidate(
        cls,
        *,
        query_profile: QueryProfile,
        domain: str,
        intent: str,
    ) -> bool:
        if domain not in (
            DOMAIN_DOCUMENTATION,
            DOMAIN_SECURITY_POLICY,
            DOMAIN_BAGGAGE_POLICY,
        ):
            return False

        if query_profile.is_short_query:
            return True

        if intent in cls.DOCUMENT_INTENTS:
            return True

        return False

    @classmethod
    def _is_hyde_candidate(
        cls,
        *,
        query_profile: QueryProfile,
        domain: str,
        intent: str,
    ) -> bool:
        if domain not in (
            DOMAIN_DOCUMENTATION,
            DOMAIN_SECURITY_POLICY,
            DOMAIN_BAGGAGE_POLICY,
        ):
            return False

        if query_profile.query_type == "natural":
            return True

        if not query_profile.is_short_query and not query_profile.has_noise:
            return True

        return False

    @classmethod
    def _is_rag_fusion_candidate(
        cls,
        *,
        query_profile: QueryProfile,
        domain: str,
        intent: str,
        profiling_diagnostics: QueryProfilingDiagnostics | None,
    ) -> bool:
        if domain not in (
            DOMAIN_DOCUMENTATION,
            DOMAIN_SECURITY_POLICY,
            DOMAIN_BAGGAGE_POLICY,
        ):
            return False

        if profiling_diagnostics is not None and profiling_diagnostics.complexity_score >= 0.60:
            return True

        if not query_profile.is_short_query and query_profile.query_type == "natural":
            return True

        return False

    # ============================================================
    # Final selection
    # ============================================================

    @classmethod
    def _select_best_strategy(
        cls,
        strategy_scores: dict[str, float],
    ) -> str:
        if not strategy_scores:
            raise StrategySelectionError(
                "No strategy scores provided.",
                stage=cls.STAGE_NAME,
            )

        best_strategy = STRATEGY_FALLBACK
        best_score = -1.0

        for strategy, score in strategy_scores.items():
            if score > best_score:
                best_strategy = strategy
                best_score = score

        if best_score <= 0.0:
            return STRATEGY_FALLBACK

        return best_strategy