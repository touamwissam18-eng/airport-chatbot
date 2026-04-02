from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Final

from app.core.exceptions import AirportAssistantError, ProcessingError

from app.step1.language_validator import (
    LanguageValidationResult,
    LanguageValidator,
)
from app.step1.query_profiler import (
    QueryProfiler,
    QueryProfilingDiagnostics,
)
from app.step1.normalizer import (
    NormalizationResult,
    QueryNormalizer,
)
from app.step1.conversation_rewriter import (
    ConversationRewriter,
    ConversationRewritingDiagnostics,
)
from app.step1.intent_classifier import (
    IntentClassificationDiagnostics,
    IntentClassifier,
)
from app.step1.entity_extractor import (
    EntityExtractionDiagnostics,
    EntityExtractor,
)
from app.step1.ambiguity_analyzer import (
    AmbiguityAnalysisDiagnostics,
    AmbiguityAnalyzer,
)
from app.step1.strategy_selector import (
    StrategySelectionDiagnostics,
    StrategySelector,
)
from app.step1.query_expanders import (
    QueryExpansionDiagnostics,
    QueryExpanders,
)
from app.step1.retrieval_plan_builder import (
    RetrievalPlanBuilder,
    RetrievalPlanBuilderDiagnostics,
)

from app.step1.schemas import RewrittenQueries, Step1Input, Step1Result


# ============================================================
# Diagnostics
# ============================================================

@dataclass(slots=True, frozen=True)
class Step1PipelineDiagnostics:
    total_duration_ms: float
    stage_durations_ms: dict[str, float]
    language_validation: dict[str, Any] = field(default_factory=dict)
    profiling: dict[str, Any] = field(default_factory=dict)
    normalization: dict[str, Any] = field(default_factory=dict)
    rewriting: dict[str, Any] = field(default_factory=dict)
    intent_classification: dict[str, Any] = field(default_factory=dict)
    entity_extraction: dict[str, Any] = field(default_factory=dict)
    ambiguity_analysis: dict[str, Any] = field(default_factory=dict)
    strategy_selection: dict[str, Any] = field(default_factory=dict)
    query_expansion: dict[str, Any] = field(default_factory=dict)
    retrieval_plan_building: dict[str, Any] = field(default_factory=dict)


# ============================================================
# Pipeline
# ============================================================

class Step1Pipeline:
    """
    Ultra-advanced orchestration pipeline for Step 1.

    Responsibilities:
    - execute all Step 1 modules in the correct order
    - preserve strict validation and anti-hallucination principles
    - collect detailed diagnostics
    - return a final Step1Result ready for downstream execution
    """

    STAGE_LANGUAGE: Final[str] = "language_validation"
    STAGE_PROFILING: Final[str] = "query_profiling"
    STAGE_NORMALIZATION: Final[str] = "normalization"
    STAGE_REWRITING: Final[str] = "rewriting"
    STAGE_INTENT: Final[str] = "intent_classification"
    STAGE_ENTITY: Final[str] = "entity_extraction"
    STAGE_AMBIGUITY: Final[str] = "ambiguity_analysis"
    STAGE_STRATEGY: Final[str] = "strategy_selection"
    STAGE_EXPANSION: Final[str] = "query_expansion"
    STAGE_BUILD: Final[str] = "retrieval_plan_building"

    @classmethod
    def run(cls, step_input: Step1Input) -> tuple[Step1Result, Step1PipelineDiagnostics]:
        total_start = perf_counter()
        durations: dict[str, float] = {}

        # ====================================================
        # 1. Language validation
        # ====================================================
        t0 = perf_counter()
        language_result = LanguageValidator.validate(step_input)

        validated_input = Step1Input(
            user_query=step_input.user_query,
            selected_language=language_result.final_language,
            session_context=step_input.session_context,
            device_context=step_input.device_context,
            query_id=step_input.query_id,
        )

        durations[cls.STAGE_LANGUAGE] = cls._time(t0)

        # ====================================================
        # 2. Profiling
        # ====================================================
        t0 = perf_counter()
        query_profile, profiling_diag = QueryProfiler.profile(validated_input)
        durations[cls.STAGE_PROFILING] = cls._time(t0)

        # ====================================================
        # 3. Normalization
        # ====================================================
        t0 = perf_counter()
        normalization_result = QueryNormalizer.normalize(
            step_input=validated_input,
            query_profile=query_profile,
        )
        durations[cls.STAGE_NORMALIZATION] = cls._time(t0)

        # ====================================================
        # 4. Rewriting
        # ====================================================
        t0 = perf_counter()
        rewritten_queries, rewriting_diag = ConversationRewriter.rewrite(
            step_input=validated_input,
            query_profile=query_profile,
            normalization_result=normalization_result,
        )
        durations[cls.STAGE_REWRITING] = cls._time(t0)

        # ====================================================
        # 5. Intent classification
        # ====================================================
        t0 = perf_counter()
        semantic, intent_diag = IntentClassifier.classify(
            step_input=validated_input,
            query_profile=query_profile,
            rewritten_queries=rewritten_queries,
            profiling_diagnostics=profiling_diag,
            rewriting_diagnostics=rewriting_diag,
        )
        durations[cls.STAGE_INTENT] = cls._time(t0)

        # ====================================================
        # 6. Entity extraction
        # ====================================================
        t0 = perf_counter()
        entities, entity_diag = EntityExtractor.extract(
            step_input=validated_input,
            semantic=semantic,
            rewritten=rewritten_queries,
        )
        durations[cls.STAGE_ENTITY] = cls._time(t0)

        # ====================================================
        # 7. Ambiguity analysis
        # ====================================================
        t0 = perf_counter()
        ambiguity, ambiguity_diag = AmbiguityAnalyzer.analyze(
            step_input=validated_input,
            query_profile=query_profile,
            semantic_understanding=semantic,
            entities=entities,
            profiling_diagnostics=profiling_diag,
            intent_diagnostics=intent_diag,
            entity_diagnostics=entity_diag,
        )
        durations[cls.STAGE_AMBIGUITY] = cls._time(t0)

        # ====================================================
        # 8. Strategy selection
        # ====================================================
        t0 = perf_counter()
        retrieval_plan, strategy_diag = StrategySelector.select(
            step_input=validated_input,
            query_profile=query_profile,
            semantic_understanding=semantic,
            entities=entities,
            ambiguity_assessment=ambiguity,
            ambiguity_diagnostics=ambiguity_diag,
            profiling_diagnostics=profiling_diag,
            intent_diagnostics=intent_diag,
            entity_diagnostics=entity_diag,
        )
        durations[cls.STAGE_STRATEGY] = cls._time(t0)

        # ====================================================
        # 9. Query expansion
        # ====================================================
        t0 = perf_counter()
        expanded_queries, expansion_diag = QueryExpanders.expand(
            step_input=validated_input,
            query_profile=query_profile,
            semantic_understanding=semantic,
            rewritten_queries=rewritten_queries,
            retrieval_plan=retrieval_plan,
            profiling_diagnostics=profiling_diag,
        )
        durations[cls.STAGE_EXPANSION] = cls._time(t0)

        # ====================================================
        # 10. Final builder
        # ====================================================
        t0 = perf_counter()
        result, builder_diag = RetrievalPlanBuilder.build(
            step_input=validated_input,
            query_profile=query_profile,
            rewritten_queries=expanded_queries,
            semantic_understanding=semantic,
            entities=entities,
            ambiguity_assessment=ambiguity,
            retrieval_plan=retrieval_plan,
            profiling_diagnostics=profiling_diag,
            intent_diagnostics=intent_diag,
            entity_diagnostics=entity_diag,
            ambiguity_diagnostics=ambiguity_diag,
            strategy_diagnostics=strategy_diag,
        )
        durations[cls.STAGE_BUILD] = cls._time(t0)

        total_time = cls._time(total_start)

        pipeline_diagnostics = Step1PipelineDiagnostics(
            total_duration_ms=total_time,
            stage_durations_ms=durations,
            language_validation=cls._serialize_language_validation(language_result),
            profiling=cls._serialize_profiling(profiling_diag),
            normalization=cls._serialize_normalization(normalization_result),
            rewriting=cls._serialize_rewriting(rewriting_diag, rewritten_queries),
            intent_classification=cls._serialize_intent(intent_diag),
            entity_extraction=cls._serialize_entities(entity_diag, entities),
            ambiguity_analysis=cls._serialize_ambiguity(ambiguity_diag),
            strategy_selection=cls._serialize_strategy(strategy_diag),
            query_expansion=cls._serialize_expansion(expansion_diag, expanded_queries),
            retrieval_plan_building=cls._serialize_builder(builder_diag),
        )

        return result, pipeline_diagnostics

    # ============================================================
    # Safe wrapper
    # ============================================================

    @classmethod
    def run_safe(
        cls,
        step_input: Step1Input,
    ) -> tuple[Step1Result | None, Step1PipelineDiagnostics | None, AirportAssistantError | None]:
        try:
            result, diagnostics = cls.run(step_input)
            return result, diagnostics, None
        except AirportAssistantError as exc:
            return None, None, exc
        except Exception as exc:
            wrapped = ProcessingError(
                message=f"Unexpected Step 1 pipeline failure: {exc}",
                stage="step1_pipeline",
                details={"exception_type": type(exc).__name__},
            )
            return None, None, wrapped

    # ============================================================
    # Timing
    # ============================================================

    @staticmethod
    def _time(start: float) -> float:
        return round((perf_counter() - start) * 1000.0, 3)

    # ============================================================
    # Serialization helpers
    # ============================================================

    @classmethod
    def _serialize_language_validation(
        cls,
        result: LanguageValidationResult,
    ) -> dict[str, Any]:
        data: dict[str, Any] = {
            "final_language": result.final_language,
            "is_supported": result.is_supported,
            "normalization_applied": result.normalization_applied,
        }

        if hasattr(result, "raw_language"):
            data["raw_language"] = getattr(result, "raw_language")

        if hasattr(result, "normalized_language"):
            data["normalized_language"] = getattr(result, "normalized_language")

        if hasattr(result, "warnings"):
            data["warnings"] = getattr(result, "warnings")

        return data

    @classmethod
    def _serialize_profiling(
        cls,
        diagnostics: QueryProfilingDiagnostics,
    ) -> dict[str, Any]:
        return {
            "cleaned_query": diagnostics.cleaned_query,
            "token_count_estimate": diagnostics.token_count_estimate,
            "character_count": diagnostics.character_count,
            "keyword_score": diagnostics.keyword_score,
            "natural_score": diagnostics.natural_score,
            "contextual_score": diagnostics.contextual_score,
            "urgency_score": diagnostics.urgency_score,
            "noise_score": diagnostics.noise_score,
            "conversational_score": diagnostics.conversational_score,
            "complexity_score": diagnostics.complexity_score,
            "matched_contextual_markers": diagnostics.matched_contextual_markers,
            "matched_urgent_markers": diagnostics.matched_urgent_markers,
            "matched_small_talk_markers": diagnostics.matched_small_talk_markers,
        }

    @classmethod
    def _serialize_normalization(
        cls,
        result: NormalizationResult,
    ) -> dict[str, Any]:
        return {
            "original_query": result.original_query,
            "normalized_query": result.normalized_query,
            "language": result.language,
            "replacements": result.replacements,
            "noise_reduction_applied": result.noise_reduction_applied,
            "airline_alias_resolved": result.airline_alias_resolved,
            "date_time_normalization_applied": result.date_time_normalization_applied,
            "abbreviation_expansion_applied": result.abbreviation_expansion_applied,
        }

    @classmethod
    def _serialize_rewriting(
        cls,
        diagnostics: ConversationRewritingDiagnostics,
        rewritten_queries: RewrittenQueries,
    ) -> dict[str, Any]:
        return {
            "used_context": diagnostics.used_context,
            "context_turn_count": diagnostics.context_turn_count,
            "selected_reference_turn": diagnostics.selected_reference_turn,
            "rewrite_strategy": diagnostics.rewrite_strategy,
            "confidence_score": diagnostics.confidence_score,
            "reasons": diagnostics.reasons,
            "normalized_query": rewritten_queries.normalized_query,
            "standalone_query": rewritten_queries.standalone_query,
            "sparse_query": rewritten_queries.sparse_query,
            "dense_query": rewritten_queries.dense_query,
            "multi_queries": rewritten_queries.multi_queries,
        }

    @classmethod
    def _serialize_intent(
        cls,
        diagnostics: IntentClassificationDiagnostics,
    ) -> dict[str, Any]:
        return {
            "text_used_for_classification": diagnostics.text_used_for_classification,
            "domain_scores": diagnostics.domain_scores,
            "intent_scores": diagnostics.intent_scores,
            "matched_rules": diagnostics.matched_rules,
            "selected_domain": diagnostics.selected_domain,
            "selected_intent": diagnostics.selected_intent,
            "confidence_score": diagnostics.confidence_score,
        }

    @classmethod
    def _serialize_entities(
        cls,
        diagnostics: EntityExtractionDiagnostics,
        entities: Any,
    ) -> dict[str, Any]:
        return {
            "text_used": diagnostics.text_used,
            "extracted_fields": diagnostics.extracted_fields,
            "missing_fields": diagnostics.missing_fields,
            "confidence_score": diagnostics.confidence_score,
            "rules_triggered": diagnostics.rules_triggered,
            "entity_count": len(entities.to_flat_dict()),
        }

    @classmethod
    def _serialize_ambiguity(
        cls,
        diagnostics: AmbiguityAnalysisDiagnostics,
    ) -> dict[str, Any]:
        return {
            "ambiguity_score": diagnostics.ambiguity_score,
            "completeness_score": diagnostics.completeness_score,
            "clarification_needed": diagnostics.clarification_needed,
            "missing_fields": diagnostics.missing_fields,
            "clarification_keys": diagnostics.clarification_keys,
            "reasons": diagnostics.reasons,
            "api_ready": diagnostics.api_ready,
            "rag_ready": diagnostics.rag_ready,
            "hybrid_ready": diagnostics.hybrid_ready,
        }

    @classmethod
    def _serialize_strategy(
        cls,
        diagnostics: StrategySelectionDiagnostics,
    ) -> dict[str, Any]:
        return {
            "selected_strategy": diagnostics.selected_strategy,
            "fallback_strategy": diagnostics.fallback_strategy,
            "strategy_scores": diagnostics.strategy_scores,
            "reasons": diagnostics.reasons,
            "api_candidate": diagnostics.api_candidate,
            "rag_candidate": diagnostics.rag_candidate,
            "hybrid_candidate": diagnostics.hybrid_candidate,
            "query2doc_candidate": diagnostics.query2doc_candidate,
            "hyde_candidate": diagnostics.hyde_candidate,
            "rag_fusion_candidate": diagnostics.rag_fusion_candidate,
        }

    @classmethod
    def _serialize_expansion(
        cls,
        diagnostics: QueryExpansionDiagnostics,
        expanded_queries: RewrittenQueries,
    ) -> dict[str, Any]:
        return {
            "selected_strategy": diagnostics.selected_strategy,
            "sparse_query": diagnostics.sparse_query,
            "dense_query": diagnostics.dense_query,
            "multi_queries": diagnostics.multi_queries,
            "expansion_notes": diagnostics.expansion_notes,
            "normalized_query": expanded_queries.normalized_query,
            "standalone_query": expanded_queries.standalone_query,
        }

    @classmethod
    def _serialize_builder(
        cls,
        diagnostics: RetrievalPlanBuilderDiagnostics,
    ) -> dict[str, Any]:
        return {
            "query_id": diagnostics.query_id,
            "selected_language": diagnostics.selected_language,
            "primary_strategy": diagnostics.primary_strategy,
            "fallback_strategy": diagnostics.fallback_strategy,
            "requires_clarification": diagnostics.requires_clarification,
            "completeness_score": diagnostics.completeness_score,
            "ambiguity_score": diagnostics.ambiguity_score,
            "entity_count": diagnostics.entity_count,
            "intent_confidence": diagnostics.intent_confidence,
            "warnings": diagnostics.warnings,
            "summary": diagnostics.summary,
        }