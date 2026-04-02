from __future__ import annotations

import pytest

from app.step1.pipeline import Step1Pipeline
from app.step1.schemas import (
    DeviceContext,
    SessionContext,
    SessionTurn,
    Step1Input,
)


# ============================================================
# Test helpers
# ============================================================

def build_step1_input(
    *,
    user_query: str,
    selected_language: str = "fr",
    session_turns: list[SessionTurn] | None = None,
    query_id: str = "test_query_001",
) -> Step1Input:
    return Step1Input(
        user_query=user_query,
        selected_language=selected_language,
        session_context=SessionContext(
            turns=session_turns or [],
            session_id="test_session_001",
            user_id="test_user_001",
        ),
        device_context=DeviceContext(
            airport_code="ALG",
            terminal="terminal 1",
            location_zone="departure",
            device_id="tablet_001",
        ),
        query_id=query_id,
    )


# ============================================================
# Input schema tests
# ============================================================

def test_step1_input_accepts_valid_minimal_data() -> None:
    step_input = build_step1_input(
        user_query="Quelle est la porte du vol AH205 ?",
        selected_language="fr",
    )

    assert step_input.user_query == "Quelle est la porte du vol AH205 ?"
    assert step_input.selected_language == "fr"
    assert step_input.query_id == "test_query_001"


def test_step1_input_rejects_empty_query() -> None:
    with pytest.raises(Exception):
        build_step1_input(
            user_query="   ",
            selected_language="fr",
        )


def test_step1_input_rejects_unsupported_language() -> None:
    with pytest.raises(Exception):
        build_step1_input(
            user_query="Where is the gate?",
            selected_language="de",
        )


# ============================================================
# End-to-end pipeline tests
# ============================================================

def test_pipeline_handles_flight_gate_request() -> None:
    step_input = build_step1_input(
        user_query="Quelle est la porte du vol AH205 ?",
        selected_language="fr",
        query_id="flight_gate_001",
    )

    result, diagnostics = Step1Pipeline.run(step_input)

    assert result is not None
    assert diagnostics is not None

    assert result.query_id == "flight_gate_001"
    assert result.selected_language == "fr"
    assert result.semantic_understanding.domain == "flight"
    assert result.semantic_understanding.intent in {
        "flight_gate",
        "flight_status",
        "flight_time",
    }

    assert result.semantic_understanding.entities.flight_number == "AH205"
    assert result.retrieval_plan.primary_strategy in {
        "direct_api",
        "clarification",
    }

    assert diagnostics.total_duration_ms >= 0
    assert "language_validation" in diagnostics.stage_durations_ms
    assert "query_profiling" in diagnostics.stage_durations_ms
    assert "entity_extraction" in diagnostics.stage_durations_ms


def test_pipeline_detects_missing_flight_number_for_gate_question() -> None:
    step_input = build_step1_input(
        user_query="Quelle est la porte ?",
        selected_language="fr",
        query_id="missing_flight_001",
    )

    result, diagnostics = Step1Pipeline.run(step_input)

    assert result is not None
    assert diagnostics is not None

    assert result.ambiguity_assessment.clarification_needed is True
    assert "flight_number" in result.ambiguity_assessment.missing_fields
    assert result.retrieval_plan.requires_clarification is True
    assert result.retrieval_plan.primary_strategy == "clarification"


def test_pipeline_handles_service_location_request() -> None:
    step_input = build_step1_input(
        user_query="Où est la pharmacie ?",
        selected_language="fr",
        query_id="service_location_001",
    )

    result, diagnostics = Step1Pipeline.run(step_input)

    assert result is not None
    assert diagnostics is not None

    assert result.semantic_understanding.domain in {
        "airport_service",
        "airport_navigation",
    }
    assert result.semantic_understanding.intent in {
        "find_service",
        "find_location",
        "wayfinding",
    }
    assert result.semantic_understanding.entities.service is not None

    assert result.retrieval_plan.primary_strategy in {
        "direct_rag",
        "hybrid_search",
        "query2doc",
        "hyde",
        "rag_fusion",
    }


def test_pipeline_handles_document_question() -> None:
    step_input = build_step1_input(
        user_query="Quels documents faut-il pour voyager ?",
        selected_language="fr",
        query_id="docs_001",
    )

    result, diagnostics = Step1Pipeline.run(step_input)

    assert result is not None
    assert diagnostics is not None

    assert result.semantic_understanding.domain == "documentation"
    assert result.semantic_understanding.intent == "document_requirements"
    assert result.retrieval_plan.primary_strategy in {
        "direct_rag",
        "hybrid_search",
        "query2doc",
        "hyde",
        "rag_fusion",
    }


def test_pipeline_handles_liquid_rules_question() -> None:
    step_input = build_step1_input(
        user_query="Puis-je prendre du parfum en bagage cabine ?",
        selected_language="fr",
        query_id="liquids_001",
    )

    result, diagnostics = Step1Pipeline.run(step_input)

    assert result is not None
    assert diagnostics is not None

    assert result.semantic_understanding.domain in {
        "security_policy",
        "baggage_policy",
    }
    assert result.semantic_understanding.intent in {
        "liquid_rules",
        "baggage_rules",
    }

    assert result.retrieval_plan.primary_strategy in {
        "direct_rag",
        "hybrid_search",
        "query2doc",
        "hyde",
        "rag_fusion",
    }


# ============================================================
# Conversation / rewriting tests
# ============================================================

def test_pipeline_rewrites_contextual_followup_gate_question() -> None:
    session_turns = [
        SessionTurn(role="user", text="Quand arrive le vol AH206 ?"),
        SessionTurn(role="assistant", text="Je vérifie les informations du vol AH206."),
    ]

    step_input = build_step1_input(
        user_query="et la porte ?",
        selected_language="fr",
        session_turns=session_turns,
        query_id="context_gate_001",
    )

    result, diagnostics = Step1Pipeline.run(step_input)

    assert result is not None
    assert diagnostics is not None

    assert result.rewritten_queries.standalone_query != ""
    assert "AH206" in result.rewritten_queries.standalone_query.upper()
    assert result.semantic_understanding.entities.flight_number == "AH206"


def test_pipeline_rewrites_contextual_followup_tomorrow_question() -> None:
    session_turns = [
        SessionTurn(role="user", text="Quand part le vol AH300 ?"),
        SessionTurn(role="assistant", text="Je cherche l'heure de départ du vol AH300."),
    ]

    step_input = build_step1_input(
        user_query="et demain ?",
        selected_language="fr",
        session_turns=session_turns,
        query_id="context_tomorrow_001",
    )

    result, diagnostics = Step1Pipeline.run(step_input)

    assert result is not None
    assert diagnostics is not None

    assert result.rewritten_queries.standalone_query != ""
    assert result.semantic_understanding.entities.flight_number == "AH300"


# ============================================================
# Query expansion tests
# ============================================================

def test_pipeline_generates_expanded_queries_for_retrieval_strategies() -> None:
    step_input = build_step1_input(
        user_query="Quelles sont les règles pour les liquides en cabine ?",
        selected_language="fr",
        query_id="expansion_001",
    )

    result, diagnostics = Step1Pipeline.run(step_input)

    assert result is not None
    assert diagnostics is not None

    assert result.rewritten_queries.standalone_query != ""
    assert result.rewritten_queries.sparse_query is not None
    assert result.rewritten_queries.dense_query is not None

    if result.retrieval_plan.primary_strategy == "rag_fusion":
        assert len(result.rewritten_queries.multi_queries) >= 1


# ============================================================
# Safety / consistency tests
# ============================================================

def test_pipeline_accepts_canonical_language() -> None:
    step_input = build_step1_input(
        user_query="Where is the gate for AH205?",
        selected_language="en",
        query_id="lang_001",
    )

    result, diagnostics = Step1Pipeline.run(step_input)

    assert result is not None
    assert diagnostics is not None

    assert result.selected_language == "en"
    assert diagnostics.language_validation["final_language"] == "en"


def test_pipeline_run_safe_returns_error_instead_of_crashing_on_invalid_input() -> None:
    result, diagnostics, error = Step1Pipeline.run_safe(None)  # type: ignore[arg-type]

    assert result is None
    assert diagnostics is None
    assert error is not None


def test_pipeline_diagnostics_contains_all_major_sections() -> None:
    step_input = build_step1_input(
        user_query="Où est le wifi ?",
        selected_language="fr",
        query_id="diag_001",
    )

    result, diagnostics = Step1Pipeline.run(step_input)

    assert result is not None
    assert diagnostics is not None

    assert diagnostics.total_duration_ms >= 0
    assert "language_validation" in diagnostics.stage_durations_ms
    assert "query_profiling" in diagnostics.stage_durations_ms
    assert "normalization" in diagnostics.stage_durations_ms
    assert "rewriting" in diagnostics.stage_durations_ms
    assert "intent_classification" in diagnostics.stage_durations_ms
    assert "entity_extraction" in diagnostics.stage_durations_ms
    assert "ambiguity_analysis" in diagnostics.stage_durations_ms
    assert "strategy_selection" in diagnostics.stage_durations_ms
    assert "query_expansion" in diagnostics.stage_durations_ms
    assert "retrieval_plan_building" in diagnostics.stage_durations_ms


# ============================================================
# Parametrized realistic airport scenarios
# ============================================================

@pytest.mark.parametrize(
    "query,language,expected_domain,expected_intent_candidates",
    [
        (
            "Quelle est la porte du vol AH205 ?",
            "fr",
            "flight",
            {"flight_gate", "flight_status", "flight_time"},
        ),
        (
            "Where is the prayer room?",
            "en",
            "airport_navigation",
            {"find_location", "find_service", "wayfinding"},
        ),
        (
            "Puis-je prendre des liquides en cabine ?",
            "fr",
            "security_policy",
            {"liquid_rules", "baggage_rules"},
        ),
        (
            "Quels documents faut-il pour voyager ?",
            "fr",
            "documentation",
            {"document_requirements"},
        ),
    ],
)
def test_pipeline_realistic_airport_scenarios(
    query: str,
    language: str,
    expected_domain: str,
    expected_intent_candidates: set[str],
) -> None:
    step_input = build_step1_input(
        user_query=query,
        selected_language=language,
        query_id="param_case",
    )

    result, diagnostics = Step1Pipeline.run(step_input)

    assert result is not None
    assert diagnostics is not None

    assert result.semantic_understanding.domain == expected_domain
    assert result.semantic_understanding.intent in expected_intent_candidates