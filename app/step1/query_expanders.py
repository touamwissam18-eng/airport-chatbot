from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

from app.core.constants import (
    DOMAIN_AIRPORT_NAVIGATION,
    DOMAIN_AIRPORT_SERVICE,
    DOMAIN_BAGGAGE_POLICY,
    DOMAIN_DOCUMENTATION,
    DOMAIN_SECURITY_POLICY,
    INTENT_BAGGAGE_RULES,
    INTENT_DOCUMENT_REQUIREMENTS,
    INTENT_FIND_LOCATION,
    INTENT_FIND_SERVICE,
    INTENT_LIQUID_RULES,
    INTENT_PROHIBITED_ITEMS,
    QUERY_TYPE_NATURAL,
    STRATEGY_DIRECT_RAG,
    STRATEGY_HYBRID_SEARCH,
    STRATEGY_HYDE,
    STRATEGY_QUERY2DOC,
    STRATEGY_RAG_FUSION,
)
from app.core.exceptions import (
    InvalidFieldValueError,
    ProcessingError,
)
from app.step1.query_profiler import QueryProfilingDiagnostics
from app.step1.schemas import (
    QueryProfile,
    RetrievalPlan,
    RewrittenQueries,
    SemanticUnderstanding,
    Step1Input,
)


# ============================================================
# Diagnostics schema
# ============================================================

@dataclass(slots=True, frozen=True)
class QueryExpansionDiagnostics:
    selected_strategy: str
    sparse_query: str
    dense_query: str
    multi_queries: list[str]
    expansion_notes: list[str] = field(default_factory=list)


# ============================================================
# Query expanders
# ============================================================

class QueryExpanders:
    """
    Advanced expansion layer for retrieval-oriented strategies.

    Responsibilities:
    - adapt rewritten standalone queries to retrieval strategy
    - prepare sparse/dense variants
    - prepare multi-query bundles for RAG Fusion
    - simulate conservative Query2doc / HyDE expansions
    - preserve user intent and avoid hallucinated business facts
    """

    STAGE_NAME: Final[str] = "query_expansion"
    MAX_MULTI_QUERIES: Final[int] = 5

    @classmethod
    def expand(
        cls,
        step_input: Step1Input,
        query_profile: QueryProfile,
        semantic_understanding: SemanticUnderstanding,
        rewritten_queries: RewrittenQueries,
        retrieval_plan: RetrievalPlan,
        profiling_diagnostics: QueryProfilingDiagnostics | None = None,
    ) -> tuple[RewrittenQueries, QueryExpansionDiagnostics]:
        cls._validate_inputs(
            step_input=step_input,
            query_profile=query_profile,
            semantic_understanding=semantic_understanding,
            rewritten_queries=rewritten_queries,
            retrieval_plan=retrieval_plan,
        )

        strategy = retrieval_plan.primary_strategy
        standalone_query = rewritten_queries.standalone_query.strip()

        if not standalone_query:
            raise ProcessingError(
                message="Standalone query is empty and cannot be expanded.",
                stage=cls.STAGE_NAME,
            )

        sparse_query = standalone_query
        dense_query = standalone_query
        multi_queries: list[str] = []
        notes: list[str] = []

        if strategy == STRATEGY_DIRECT_RAG:
            sparse_query, dense_query, notes = cls._expand_for_direct_rag(
                standalone_query=standalone_query,
                semantic_understanding=semantic_understanding,
            )

        elif strategy == STRATEGY_HYBRID_SEARCH:
            sparse_query, dense_query, notes = cls._expand_for_hybrid_search(
                standalone_query=standalone_query,
                semantic_understanding=semantic_understanding,
            )

        elif strategy == STRATEGY_QUERY2DOC:
            sparse_query, dense_query, notes = cls._expand_for_query2doc(
                standalone_query=standalone_query,
                semantic_understanding=semantic_understanding,
            )

        elif strategy == STRATEGY_HYDE:
            sparse_query, dense_query, notes = cls._expand_for_hyde(
                standalone_query=standalone_query,
                semantic_understanding=semantic_understanding,
            )

        elif strategy == STRATEGY_RAG_FUSION:
            sparse_query, dense_query, multi_queries, notes = cls._expand_for_rag_fusion(
                standalone_query=standalone_query,
                semantic_understanding=semantic_understanding,
                profiling_diagnostics=profiling_diagnostics,
            )

        else:
            notes.append("No expansion applied for current strategy.")

        expanded_queries = RewrittenQueries(
            normalized_query=rewritten_queries.normalized_query,
            standalone_query=standalone_query,
            sparse_query=sparse_query,
            dense_query=dense_query,
            multi_queries=multi_queries,
        )

        diagnostics = QueryExpansionDiagnostics(
            selected_strategy=strategy,
            sparse_query=sparse_query,
            dense_query=dense_query,
            multi_queries=multi_queries,
            expansion_notes=notes,
        )

        return expanded_queries, diagnostics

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
        rewritten_queries: RewrittenQueries,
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

        if not isinstance(semantic_understanding, SemanticUnderstanding):
            raise InvalidFieldValueError(
                field_name="semantic_understanding",
                field_value=semantic_understanding,
                expected="SemanticUnderstanding",
                stage=cls.STAGE_NAME,
            )

        if not isinstance(rewritten_queries, RewrittenQueries):
            raise InvalidFieldValueError(
                field_name="rewritten_queries",
                field_value=rewritten_queries,
                expected="RewrittenQueries",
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
    # Direct RAG
    # ============================================================

    @classmethod
    def _expand_for_direct_rag(
        cls,
        *,
        standalone_query: str,
        semantic_understanding: SemanticUnderstanding,
    ) -> tuple[str, str, list[str]]:
        notes: list[str] = []

        sparse_query = standalone_query
        dense_query = standalone_query

        if semantic_understanding.domain in {
            DOMAIN_DOCUMENTATION,
            DOMAIN_SECURITY_POLICY,
            DOMAIN_BAGGAGE_POLICY,
        }:
            dense_query = f"{standalone_query} official airport rules policy procedure"
            notes.append("Dense query lightly enriched with policy/procedure terms.")

        return sparse_query, dense_query, notes

    # ============================================================
    # Hybrid search
    # ============================================================

    @classmethod
    def _expand_for_hybrid_search(
        cls,
        *,
        standalone_query: str,
        semantic_understanding: SemanticUnderstanding,
    ) -> tuple[str, str, list[str]]:
        notes: list[str] = []

        sparse_query = standalone_query
        dense_query = standalone_query

        if semantic_understanding.domain == DOMAIN_BAGGAGE_POLICY:
            sparse_query = f"{standalone_query} baggage cabin checked allowance"
            dense_query = f"{standalone_query} airport baggage policy carry-on checked baggage rules"
            notes.append("Hybrid expansion added baggage-related lexical and semantic hints.")

        elif semantic_understanding.domain == DOMAIN_SECURITY_POLICY:
            sparse_query = f"{standalone_query} security liquids prohibited allowed"
            dense_query = f"{standalone_query} airport security policy prohibited items liquids screening rules"
            notes.append("Hybrid expansion added security-related lexical and semantic hints.")

        elif semantic_understanding.domain == DOMAIN_DOCUMENTATION:
            sparse_query = f"{standalone_query} passport visa boarding pass identity"
            dense_query = f"{standalone_query} travel document requirements passport visa airport boarding rules"
            notes.append("Hybrid expansion added documentation-related lexical and semantic hints.")

        return sparse_query, dense_query, notes

    # ============================================================
    # Query2doc
    # ============================================================

    @classmethod
    def _expand_for_query2doc(
        cls,
        *,
        standalone_query: str,
        semantic_understanding: SemanticUnderstanding,
    ) -> tuple[str, str, list[str]]:
        notes: list[str] = []

        dense_query = standalone_query
        sparse_query = standalone_query

        if semantic_understanding.intent == INTENT_LIQUID_RULES:
            dense_query = (
                f"{standalone_query}. Information about liquid restrictions in airport security, "
                f"including allowed quantities, 100ml limits, and cabin baggage screening."
            )
            notes.append("Query2doc expansion generated a conservative liquid-rules pseudo-document.")

        elif semantic_understanding.intent == INTENT_PROHIBITED_ITEMS:
            dense_query = (
                f"{standalone_query}. Information about prohibited items at airport security, "
                f"including restricted objects, dangerous goods, and screening rules."
            )
            notes.append("Query2doc expansion generated a conservative prohibited-items pseudo-document.")

        elif semantic_understanding.intent == INTENT_DOCUMENT_REQUIREMENTS:
            dense_query = (
                f"{standalone_query}. Information about required travel documents, "
                f"including passport, visa, identity verification, and boarding documents."
            )
            notes.append("Query2doc expansion generated a conservative document-requirements pseudo-document.")

        else:
            dense_query = (
                f"{standalone_query}. Official airport procedure, passenger guidance, and operational policy information."
            )
            notes.append("Query2doc applied a generic conservative pseudo-document expansion.")

        return sparse_query, dense_query, notes

    # ============================================================
    # HyDE
    # ============================================================

    @classmethod
    def _expand_for_hyde(
        cls,
        *,
        standalone_query: str,
        semantic_understanding: SemanticUnderstanding,
    ) -> tuple[str, str, list[str]]:
        notes: list[str] = []

        sparse_query = standalone_query

        if semantic_understanding.intent == INTENT_LIQUID_RULES:
            dense_query = (
                "Passengers are usually allowed to carry limited liquid quantities in cabin baggage, "
                "subject to airport security rules, container size limits, and screening requirements. "
                f"Question: {standalone_query}"
            )
            notes.append("HyDE created a conservative hypothetical liquid-rules answer.")

        elif semantic_understanding.intent == INTENT_BAGGAGE_RULES:
            dense_query = (
                "Baggage rules generally distinguish cabin baggage and checked baggage, "
                "with limits depending on airline and airport procedures. "
                f"Question: {standalone_query}"
            )
            notes.append("HyDE created a conservative hypothetical baggage-rules answer.")

        elif semantic_understanding.intent == INTENT_DOCUMENT_REQUIREMENTS:
            dense_query = (
                "Travel document requirements may include passport, visa, identity verification, "
                "and boarding documentation depending on destination and airline policy. "
                f"Question: {standalone_query}"
            )
            notes.append("HyDE created a conservative hypothetical document-requirements answer.")

        else:
            dense_query = (
                "This query refers to official airport guidance, procedures, or passenger information. "
                f"Question: {standalone_query}"
            )
            notes.append("HyDE applied a generic conservative hypothetical answer expansion.")

        return sparse_query, dense_query, notes

    # ============================================================
    # RAG Fusion
    # ============================================================

    @classmethod
    def _expand_for_rag_fusion(
        cls,
        *,
        standalone_query: str,
        semantic_understanding: SemanticUnderstanding,
        profiling_diagnostics: QueryProfilingDiagnostics | None,
    ) -> tuple[str, str, list[str], list[str]]:
        notes: list[str] = []
        sparse_query = standalone_query
        dense_query = standalone_query
        multi_queries: list[str] = [standalone_query]

        intent = semantic_understanding.intent
        domain = semantic_understanding.domain

        if intent == INTENT_LIQUID_RULES:
            multi_queries.extend([
                "airport liquid restrictions in cabin baggage",
                "allowed liquid quantity airport security",
                "100ml liquid rule airport carry-on baggage",
            ])
            notes.append("RAG Fusion created multiple liquid-rules retrieval views.")

        elif intent == INTENT_PROHIBITED_ITEMS:
            multi_queries.extend([
                "airport prohibited items security screening",
                "items not allowed in carry-on baggage",
                "dangerous goods airport security rules",
            ])
            notes.append("RAG Fusion created multiple prohibited-items retrieval views.")

        elif intent == INTENT_DOCUMENT_REQUIREMENTS:
            multi_queries.extend([
                "required travel documents airport",
                "passport visa boarding documents requirements",
                "identity verification travel document rules",
            ])
            notes.append("RAG Fusion created multiple document-requirements retrieval views.")

        elif domain in {DOMAIN_AIRPORT_SERVICE, DOMAIN_AIRPORT_NAVIGATION}:
            multi_queries.extend([
                f"{standalone_query} airport location",
                f"{standalone_query} airport service location",
                f"{standalone_query} where to find at airport",
            ])
            notes.append("RAG Fusion created location/service-oriented retrieval variants.")

        else:
            multi_queries.extend([
                f"{standalone_query} official procedure",
                f"{standalone_query} passenger information",
                f"{standalone_query} airport policy",
            ])
            notes.append("RAG Fusion applied generic multi-view retrieval variants.")

        if profiling_diagnostics is not None and profiling_diagnostics.complexity_score >= 0.70:
            multi_queries.append(f"{standalone_query} detailed conditions exceptions")
            notes.append("High complexity added a detailed conditions/exceptions retrieval view.")

        multi_queries = cls._deduplicate_preserve_order(multi_queries)[: cls.MAX_MULTI_QUERIES]

        return sparse_query, dense_query, multi_queries, notes

    # ============================================================
    # Utility
    # ============================================================

    @classmethod
    def _deduplicate_preserve_order(
        cls,
        items: list[str],
    ) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []

        for item in items:
            normalized = item.strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            result.append(normalized)

        return result