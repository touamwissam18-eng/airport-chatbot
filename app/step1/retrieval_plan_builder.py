from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final

from app.core.exceptions import (
    InvalidFieldValueError,
    RetrievalPlanError,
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
    RewrittenQueries,
    SemanticUnderstanding,
    Step1Input,
    Step1Result,
)
from app.step1.strategy_selector import StrategySelectionDiagnostics


# ============================================================
# Diagnostics schema
# ============================================================

@dataclass(slots=True, frozen=True)
class RetrievalPlanBuilderDiagnostics:
    query_id: str
    selected_language: str
    primary_strategy: str
    fallback_strategy: str
    requires_clarification: bool
    completeness_score: float
    ambiguity_score: float
    entity_count: int
    intent_confidence: float
    warnings: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


# ============================================================
# Retrieval plan builder
# ============================================================

class RetrievalPlanBuilder:
    """
    Final assembler for Step 1.

    Responsibilities:
    - consolidate all outputs produced during Step 1
    - validate internal consistency between them
    - prepare a stable RetrievalPlan
    - build the final Step1Result object
    - expose diagnostics for logging / monitoring / debugging
    """

    STAGE_NAME: Final[str] = "retrieval_plan_building"

    @classmethod
    def build(
        cls,
        step_input: Step1Input,
        query_profile: QueryProfile,
        rewritten_queries: RewrittenQueries,
        semantic_understanding: SemanticUnderstanding,
        entities: ExtractedEntities,
        ambiguity_assessment: AmbiguityAssessment,
        retrieval_plan: RetrievalPlan,
        profiling_diagnostics: QueryProfilingDiagnostics | None = None,
        intent_diagnostics: IntentClassificationDiagnostics | None = None,
        entity_diagnostics: EntityExtractionDiagnostics | None = None,
        ambiguity_diagnostics: AmbiguityAnalysisDiagnostics | None = None,
        strategy_diagnostics: StrategySelectionDiagnostics | None = None,
    ) -> tuple[Step1Result, RetrievalPlanBuilderDiagnostics]:
        cls._validate_inputs(
            step_input=step_input,
            query_profile=query_profile,
            rewritten_queries=rewritten_queries,
            semantic_understanding=semantic_understanding,
            entities=entities,
            ambiguity_assessment=ambiguity_assessment,
            retrieval_plan=retrieval_plan,
        )

        warnings: list[str] = []

        # ====================================================
        # 1. Internal consistency checks
        # ====================================================
        cls._validate_strategy_consistency(
            ambiguity_assessment=ambiguity_assessment,
            retrieval_plan=retrieval_plan,
        )

        cls._validate_semantic_entity_consistency(
            semantic_understanding=semantic_understanding,
            entities=entities,
            warnings=warnings,
        )

        # ====================================================
        # 2. Merge entities into semantic understanding
        # ====================================================
        merged_semantic_understanding = SemanticUnderstanding(
            domain=semantic_understanding.domain,
            intent=semantic_understanding.intent,
            intent_confidence=semantic_understanding.intent_confidence,
            entities=entities,
            sub_intents=semantic_understanding.sub_intents,
        )

        # ====================================================
        # 3. Build debug info payload
        # ====================================================
        debug_info = cls._build_debug_info(
            profiling_diagnostics=profiling_diagnostics,
            intent_diagnostics=intent_diagnostics,
            entity_diagnostics=entity_diagnostics,
            ambiguity_diagnostics=ambiguity_diagnostics,
            strategy_diagnostics=strategy_diagnostics,
            warnings=warnings,
        )

        # ====================================================
        # 4. Final Step1Result
        # ====================================================
        query_id = step_input.query_id or cls._build_fallback_query_id(step_input)

        step1_result = Step1Result(
            query_id=query_id,
            selected_language=step_input.selected_language,
            original_query=step_input.user_query,
            query_profile=query_profile,
            rewritten_queries=rewritten_queries,
            semantic_understanding=merged_semantic_understanding,
            ambiguity_assessment=ambiguity_assessment,
            retrieval_plan=retrieval_plan,
            debug_info=debug_info,
        )

        # ====================================================
        # 5. Diagnostics
        # ====================================================
        diagnostics = RetrievalPlanBuilderDiagnostics(
            query_id=query_id,
            selected_language=step_input.selected_language,
            primary_strategy=retrieval_plan.primary_strategy,
            fallback_strategy=retrieval_plan.fallback_strategy,
            requires_clarification=retrieval_plan.requires_clarification,
            completeness_score=ambiguity_assessment.completeness_score,
            ambiguity_score=ambiguity_assessment.ambiguity_score,
            entity_count=len(entities.to_flat_dict()),
            intent_confidence=merged_semantic_understanding.intent_confidence,
            warnings=warnings,
            summary={
                "domain": merged_semantic_understanding.domain,
                "intent": merged_semantic_understanding.intent,
                "sub_intents": merged_semantic_understanding.sub_intents,
                "api_ready": retrieval_plan.api_ready,
                "rag_ready": retrieval_plan.rag_ready,
                "hybrid_ready": retrieval_plan.hybrid_ready,
                "clarification_needed": ambiguity_assessment.clarification_needed,
                "missing_fields": ambiguity_assessment.missing_fields,
            },
        )

        return step1_result, diagnostics

    # ============================================================
    # Validation
    # ============================================================

    @classmethod
    def _validate_inputs(
        cls,
        *,
        step_input: Step1Input,
        query_profile: QueryProfile,
        rewritten_queries: RewrittenQueries,
        semantic_understanding: SemanticUnderstanding,
        entities: ExtractedEntities,
        ambiguity_assessment: AmbiguityAssessment,
        retrieval_plan: RetrievalPlan,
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

        if not isinstance(rewritten_queries, RewrittenQueries):
            raise InvalidFieldValueError(
                field_name="rewritten_queries",
                field_value=rewritten_queries,
                expected="RewrittenQueries",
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

        if not isinstance(retrieval_plan, RetrievalPlan):
            raise InvalidFieldValueError(
                field_name="retrieval_plan",
                field_value=retrieval_plan,
                expected="RetrievalPlan",
                stage=cls.STAGE_NAME,
            )

    # ============================================================
    # Consistency checks
    # ============================================================

    @classmethod
    def _validate_strategy_consistency(
        cls,
        *,
        ambiguity_assessment: AmbiguityAssessment,
        retrieval_plan: RetrievalPlan,
    ) -> None:
        if ambiguity_assessment.clarification_needed and not retrieval_plan.requires_clarification:
            raise RetrievalPlanError(
                "Ambiguity assessment requires clarification but retrieval plan does not.",
                stage=cls.STAGE_NAME,
                details={
                    "ambiguity_clarification_needed": ambiguity_assessment.clarification_needed,
                    "retrieval_plan_requires_clarification": retrieval_plan.requires_clarification,
                },
            )

        if retrieval_plan.requires_clarification:
            if retrieval_plan.api_ready or retrieval_plan.rag_ready or retrieval_plan.hybrid_ready:
                raise RetrievalPlanError(
                    "Clarification plan cannot be simultaneously marked as ready for retrieval execution.",
                    stage=cls.STAGE_NAME,
                    details={
                        "api_ready": retrieval_plan.api_ready,
                        "rag_ready": retrieval_plan.rag_ready,
                        "hybrid_ready": retrieval_plan.hybrid_ready,
                    },
                )

    @classmethod
    def _validate_semantic_entity_consistency(
        cls,
        *,
        semantic_understanding: SemanticUnderstanding,
        entities: ExtractedEntities,
        warnings: list[str],
    ) -> None:
        """
        Conservative validation:
        raise only on hard contradictions, otherwise store warnings.
        """
        if semantic_understanding.domain == "flight":
            if semantic_understanding.intent.startswith("flight") and not entities.flight_number:
                warnings.append(
                    "Flight-related intent detected without extracted flight number."
                )

        if semantic_understanding.intent == "find_service" and not entities.service:
            warnings.append(
                "Service-finding intent detected without extracted service entity."
            )

        if semantic_understanding.intent == "find_location" and not entities.service:
            warnings.append(
                "Location-finding intent detected without explicit service/location entity."
            )

    # ============================================================
    # Debug payload
    # ============================================================

    @classmethod
    def _build_debug_info(
        cls,
        *,
        profiling_diagnostics: QueryProfilingDiagnostics | None,
        intent_diagnostics: IntentClassificationDiagnostics | None,
        entity_diagnostics: EntityExtractionDiagnostics | None,
        ambiguity_diagnostics: AmbiguityAnalysisDiagnostics | None,
        strategy_diagnostics: StrategySelectionDiagnostics | None,
        warnings: list[str],
    ) -> dict[str, Any]:
        debug_info: dict[str, Any] = {
            "warnings": warnings,
        }

        if profiling_diagnostics is not None:
            debug_info["profiling"] = {
                "cleaned_query": profiling_diagnostics.cleaned_query,
                "token_count_estimate": profiling_diagnostics.token_count_estimate,
                "character_count": profiling_diagnostics.character_count,
                "keyword_score": profiling_diagnostics.keyword_score,
                "natural_score": profiling_diagnostics.natural_score,
                "contextual_score": profiling_diagnostics.contextual_score,
                "urgency_score": profiling_diagnostics.urgency_score,
                "noise_score": profiling_diagnostics.noise_score,
                "conversational_score": profiling_diagnostics.conversational_score,
                "complexity_score": profiling_diagnostics.complexity_score,
                "matched_contextual_markers": profiling_diagnostics.matched_contextual_markers,
                "matched_urgent_markers": profiling_diagnostics.matched_urgent_markers,
                "matched_small_talk_markers": profiling_diagnostics.matched_small_talk_markers,
            }

        if intent_diagnostics is not None:
            debug_info["intent_classification"] = {
                "text_used_for_classification": intent_diagnostics.text_used_for_classification,
                "domain_scores": intent_diagnostics.domain_scores,
                "intent_scores": intent_diagnostics.intent_scores,
                "matched_rules": intent_diagnostics.matched_rules,
                "selected_domain": intent_diagnostics.selected_domain,
                "selected_intent": intent_diagnostics.selected_intent,
                "confidence_score": intent_diagnostics.confidence_score,
            }

        if entity_diagnostics is not None:
            debug_info["entity_extraction"] = {
                "text_used": entity_diagnostics.text_used,
                "extracted_fields": entity_diagnostics.extracted_fields,
                "missing_fields": entity_diagnostics.missing_fields,
                "confidence_score": entity_diagnostics.confidence_score,
                "rules_triggered": entity_diagnostics.rules_triggered,
            }

        if ambiguity_diagnostics is not None:
            debug_info["ambiguity_analysis"] = {
                "ambiguity_score": ambiguity_diagnostics.ambiguity_score,
                "completeness_score": ambiguity_diagnostics.completeness_score,
                "clarification_needed": ambiguity_diagnostics.clarification_needed,
                "missing_fields": ambiguity_diagnostics.missing_fields,
                "clarification_keys": ambiguity_diagnostics.clarification_keys,
                "reasons": ambiguity_diagnostics.reasons,
                "api_ready": ambiguity_diagnostics.api_ready,
                "rag_ready": ambiguity_diagnostics.rag_ready,
                "hybrid_ready": ambiguity_diagnostics.hybrid_ready,
            }

        if strategy_diagnostics is not None:
            debug_info["strategy_selection"] = {
                "selected_strategy": strategy_diagnostics.selected_strategy,
                "fallback_strategy": strategy_diagnostics.fallback_strategy,
                "strategy_scores": strategy_diagnostics.strategy_scores,
                "reasons": strategy_diagnostics.reasons,
                "api_candidate": strategy_diagnostics.api_candidate,
                "rag_candidate": strategy_diagnostics.rag_candidate,
                "hybrid_candidate": strategy_diagnostics.hybrid_candidate,
                "query2doc_candidate": strategy_diagnostics.query2doc_candidate,
                "hyde_candidate": strategy_diagnostics.hyde_candidate,
                "rag_fusion_candidate": strategy_diagnostics.rag_fusion_candidate,
            }

        return debug_info

    # ============================================================
    # Query ID fallback
    # ============================================================

    @classmethod
    def _build_fallback_query_id(
        cls,
        step_input: Step1Input,
    ) -> str:
        """
        Build a deterministic lightweight fallback query id
        when no explicit query_id was provided.
        """
        base = f"{step_input.selected_language}:{step_input.user_query.strip()}"
        suffix = abs(hash(base)) % 10_000_000
        return f"q_{suffix}"