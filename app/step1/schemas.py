from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from app.core.constants import (
    CLARIFICATION_REQUIRED_THRESHOLD,
    DEFAULT_LANGUAGE_CONFIDENCE,
    EMPTY_TEXT,
    HIGH_COMPLETENESS_THRESHOLD,
    LANGUAGE_UNKNOWN,
    MAX_ENTITY_VALUE_LENGTH,
    MAX_QUERY_LENGTH,
    MAX_SERVICE_NAME_LENGTH,
    MAX_STANDALONE_QUERY_LENGTH,
    MIN_QUERY_LENGTH,
    QUERY_TYPE_UNKNOWN,
    DOMAIN_UNKNOWN,
    INTENT_UNKNOWN,
    STRATEGY_CLARIFICATION,
    STRATEGY_FALLBACK,
    SUPPORTED_DOMAINS,
    SUPPORTED_INTERFACE_LANGUAGES,
    SUPPORTED_INTENTS,
    SUPPORTED_QUERY_TYPES,
    SUPPORTED_RETRIEVAL_STRATEGIES,
    UNKNOWN_VALUE,
)
from app.core.exceptions import (
    InvalidFieldValueError,
    MissingRequiredFieldError,
    QueryValidationError,
    SessionContextError,
    UnsupportedLanguageError,
    ValidationError,
)


# ============================================================
# Helper validation functions
# ============================================================

def _ensure_non_empty_string(
    value: str,
    *,
    field_name: str,
    stage: str,
    max_length: Optional[int] = None,
) -> str:
    if value is None:
        raise MissingRequiredFieldError(field_name, stage=stage)

    if not isinstance(value, str):
        raise InvalidFieldValueError(
            field_name=field_name,
            field_value=value,
            expected="a string",
            stage=stage,
        )

    cleaned = value.strip()

    if not cleaned:
        raise QueryValidationError(
            f"Field '{field_name}' cannot be empty.",
            stage=stage,
            details={"field_name": field_name},
        )

    if max_length is not None and len(cleaned) > max_length:
        raise QueryValidationError(
            f"Field '{field_name}' exceeds maximum length of {max_length}.",
            stage=stage,
            details={
                "field_name": field_name,
                "max_length": max_length,
                "actual_length": len(cleaned),
            },
        )

    return cleaned


def _ensure_optional_string(
    value: Optional[str],
    *,
    field_name: str,
    stage: str,
    max_length: Optional[int] = None,
) -> Optional[str]:
    if value is None:
        return None

    if not isinstance(value, str):
        raise InvalidFieldValueError(
            field_name=field_name,
            field_value=value,
            expected="a string or None",
            stage=stage,
        )

    cleaned = value.strip()

    if not cleaned:
        return None

    if max_length is not None and len(cleaned) > max_length:
        raise ValidationError(
            f"Field '{field_name}' exceeds maximum length of {max_length}.",
            stage=stage,
            details={
                "field_name": field_name,
                "max_length": max_length,
                "actual_length": len(cleaned),
            },
        )

    return cleaned


def _ensure_probability(
    value: float,
    *,
    field_name: str,
    stage: str,
) -> float:
    if not isinstance(value, (int, float)):
        raise InvalidFieldValueError(
            field_name=field_name,
            field_value=value,
            expected="a float between 0.0 and 1.0",
            stage=stage,
        )

    parsed = float(value)

    if parsed < 0.0 or parsed > 1.0:
        raise InvalidFieldValueError(
            field_name=field_name,
            field_value=value,
            expected="a float between 0.0 and 1.0",
            stage=stage,
        )

    return parsed


def _ensure_list_of_strings(
    values: list[str],
    *,
    field_name: str,
    stage: str,
    allow_empty: bool = True,
    max_item_length: Optional[int] = None,
) -> list[str]:
    if not isinstance(values, list):
        raise InvalidFieldValueError(
            field_name=field_name,
            field_value=values,
            expected="a list of strings",
            stage=stage,
        )

    cleaned_items: list[str] = []

    for item in values:
        if not isinstance(item, str):
            raise InvalidFieldValueError(
                field_name=field_name,
                field_value=item,
                expected="each item must be a string",
                stage=stage,
            )

        cleaned = item.strip()

        if not cleaned:
            continue

        if max_item_length is not None and len(cleaned) > max_item_length:
            raise ValidationError(
                f"An item in '{field_name}' exceeds maximum length of {max_item_length}.",
                stage=stage,
                details={
                    "field_name": field_name,
                    "max_item_length": max_item_length,
                    "item": cleaned,
                },
            )

        cleaned_items.append(cleaned)

    if not allow_empty and not cleaned_items:
        raise ValidationError(
            f"Field '{field_name}' cannot be empty.",
            stage=stage,
            details={"field_name": field_name},
        )

    return cleaned_items


# ============================================================
# Input schemas
# ============================================================

@dataclass(slots=True, frozen=True)
class SessionTurn:
    role: str
    text: str

    def __post_init__(self) -> None:
        stage = "session_context_validation"

        role_cleaned = _ensure_non_empty_string(
            self.role,
            field_name="role",
            stage=stage,
            max_length=30,
        )
        text_cleaned = _ensure_non_empty_string(
            self.text,
            field_name="text",
            stage=stage,
            max_length=MAX_STANDALONE_QUERY_LENGTH,
        )

        allowed_roles = {"user", "assistant", "system"}

        if role_cleaned not in allowed_roles:
            raise InvalidFieldValueError(
                field_name="role",
                field_value=role_cleaned,
                expected=f"one of {sorted(allowed_roles)}",
                stage=stage,
            )

        object.__setattr__(self, "role", role_cleaned)
        object.__setattr__(self, "text", text_cleaned)


@dataclass(slots=True, frozen=True)
class SessionContext:
    turns: list[SessionTurn] = field(default_factory=list)
    session_id: Optional[str] = None
    user_id: Optional[str] = None

    def __post_init__(self) -> None:
        stage = "session_context_validation"

        if not isinstance(self.turns, list):
            raise SessionContextError(
                "Session turns must be provided as a list.",
                stage=stage,
                details={"field_name": "turns"},
            )

        validated_turns: list[SessionTurn] = []
        for turn in self.turns:
            if not isinstance(turn, SessionTurn):
                raise SessionContextError(
                    "Each session turn must be a SessionTurn instance.",
                    stage=stage,
                    details={"invalid_item": repr(turn)},
                )
            validated_turns.append(turn)

        object.__setattr__(self, "turns", validated_turns)
        object.__setattr__(
            self,
            "session_id",
            _ensure_optional_string(
                self.session_id,
                field_name="session_id",
                stage=stage,
                max_length=100,
            ),
        )
        object.__setattr__(
            self,
            "user_id",
            _ensure_optional_string(
                self.user_id,
                field_name="user_id",
                stage=stage,
                max_length=100,
            ),
        )


@dataclass(slots=True, frozen=True)
class DeviceContext:
    airport_code: Optional[str] = None
    terminal: Optional[str] = None
    location_zone: Optional[str] = None
    device_id: Optional[str] = None

    def __post_init__(self) -> None:
        stage = "device_context_validation"

        object.__setattr__(
            self,
            "airport_code",
            _ensure_optional_string(
                self.airport_code,
                field_name="airport_code",
                stage=stage,
                max_length=10,
            ),
        )
        object.__setattr__(
            self,
            "terminal",
            _ensure_optional_string(
                self.terminal,
                field_name="terminal",
                stage=stage,
                max_length=30,
            ),
        )
        object.__setattr__(
            self,
            "location_zone",
            _ensure_optional_string(
                self.location_zone,
                field_name="location_zone",
                stage=stage,
                max_length=50,
            ),
        )
        object.__setattr__(
            self,
            "device_id",
            _ensure_optional_string(
                self.device_id,
                field_name="device_id",
                stage=stage,
                max_length=100,
            ),
        )


@dataclass(slots=True, frozen=True)
class Step1Input:
    user_query: str
    selected_language: str
    session_context: SessionContext = field(default_factory=SessionContext)
    device_context: DeviceContext = field(default_factory=DeviceContext)
    query_id: Optional[str] = None

    def __post_init__(self) -> None:
        stage = "step1_input_validation"

        query_cleaned = _ensure_non_empty_string(
            self.user_query,
            field_name="user_query",
            stage=stage,
            max_length=MAX_QUERY_LENGTH,
        )

        if len(query_cleaned) < MIN_QUERY_LENGTH:
            raise QueryValidationError(
                "User query is shorter than the minimum allowed length.",
                stage=stage,
                details={
                    "field_name": "user_query",
                    "min_length": MIN_QUERY_LENGTH,
                    "actual_length": len(query_cleaned),
                },
            )

        language_cleaned = _ensure_non_empty_string(
            self.selected_language,
            field_name="selected_language",
            stage=stage,
            max_length=10,
        )

        if language_cleaned not in SUPPORTED_INTERFACE_LANGUAGES:
            raise UnsupportedLanguageError(
                "Selected language is not supported.",
                stage=stage,
                details={
                    "selected_language": language_cleaned,
                    "supported_languages": SUPPORTED_INTERFACE_LANGUAGES,
                },
            )

        if not isinstance(self.session_context, SessionContext):
            raise InvalidFieldValueError(
                field_name="session_context",
                field_value=self.session_context,
                expected="SessionContext",
                stage=stage,
            )

        if not isinstance(self.device_context, DeviceContext):
            raise InvalidFieldValueError(
                field_name="device_context",
                field_value=self.device_context,
                expected="DeviceContext",
                stage=stage,
            )

        object.__setattr__(self, "user_query", query_cleaned)
        object.__setattr__(self, "selected_language", language_cleaned)
        object.__setattr__(
            self,
            "query_id",
            _ensure_optional_string(
                self.query_id,
                field_name="query_id",
                stage=stage,
                max_length=100,
            ),
        )


# ============================================================
# Intermediate understanding schemas
# ============================================================

@dataclass(slots=True, frozen=True)
class QueryProfile:
    query_type: str = QUERY_TYPE_UNKNOWN
    is_short_query: bool = False
    is_conversational: bool = False
    is_context_dependent: bool = False
    is_urgent: bool = False
    has_noise: bool = False
    token_count_estimate: int = 0
    character_count: int = 0

    def __post_init__(self) -> None:
        stage = "query_profile_validation"

        if self.query_type not in SUPPORTED_QUERY_TYPES:
            raise InvalidFieldValueError(
                field_name="query_type",
                field_value=self.query_type,
                expected=f"one of {SUPPORTED_QUERY_TYPES}",
                stage=stage,
            )

        if self.token_count_estimate < 0:
            raise InvalidFieldValueError(
                field_name="token_count_estimate",
                field_value=self.token_count_estimate,
                expected="an integer >= 0",
                stage=stage,
            )

        if self.character_count < 0:
            raise InvalidFieldValueError(
                field_name="character_count",
                field_value=self.character_count,
                expected="an integer >= 0",
                stage=stage,
            )


@dataclass(slots=True, frozen=True)
class ExtractedEntities:
    flight_number: Optional[str] = None
    airline: Optional[str] = None
    origin: Optional[str] = None
    destination: Optional[str] = None
    date: Optional[str] = None
    time: Optional[str] = None
    terminal: Optional[str] = None
    gate: Optional[str] = None
    service: Optional[str] = None
    baggage_type: Optional[str] = None
    document_type: Optional[str] = None
    raw_entities: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        stage = "entity_validation"

        for field_name in (
            "flight_number",
            "airline",
            "origin",
            "destination",
            "date",
            "time",
            "terminal",
            "gate",
            "baggage_type",
            "document_type",
        ):
            object.__setattr__(
                self,
                field_name,
                _ensure_optional_string(
                    getattr(self, field_name),
                    field_name=field_name,
                    stage=stage,
                    max_length=MAX_ENTITY_VALUE_LENGTH,
                ),
            )

        object.__setattr__(
            self,
            "service",
            _ensure_optional_string(
                self.service,
                field_name="service",
                stage=stage,
                max_length=MAX_SERVICE_NAME_LENGTH,
            ),
        )

        if not isinstance(self.raw_entities, dict):
            raise InvalidFieldValueError(
                field_name="raw_entities",
                field_value=self.raw_entities,
                expected="a dictionary[str, str]",
                stage=stage,
            )

        normalized_raw_entities: dict[str, str] = {}
        for key, value in self.raw_entities.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise InvalidFieldValueError(
                    field_name="raw_entities",
                    field_value=self.raw_entities,
                    expected="a dictionary[str, str]",
                    stage=stage,
                )
            normalized_raw_entities[key.strip()] = value.strip()

        object.__setattr__(self, "raw_entities", normalized_raw_entities)

    def to_flat_dict(self) -> dict[str, str]:
        data: dict[str, str] = {}

        for field_name in (
            "flight_number",
            "airline",
            "origin",
            "destination",
            "date",
            "time",
            "terminal",
            "gate",
            "service",
            "baggage_type",
            "document_type",
        ):
            value = getattr(self, field_name)
            if value:
                data[field_name] = value

        data.update(self.raw_entities)
        return data


@dataclass(slots=True, frozen=True)
class SemanticUnderstanding:
    domain: str = DOMAIN_UNKNOWN
    intent: str = INTENT_UNKNOWN
    intent_confidence: float = 0.0
    entities: ExtractedEntities = field(default_factory=ExtractedEntities)
    sub_intents: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        stage = "semantic_understanding_validation"

        if self.domain not in SUPPORTED_DOMAINS:
            raise InvalidFieldValueError(
                field_name="domain",
                field_value=self.domain,
                expected=f"one of {SUPPORTED_DOMAINS}",
                stage=stage,
            )

        if self.intent not in SUPPORTED_INTENTS:
            raise InvalidFieldValueError(
                field_name="intent",
                field_value=self.intent,
                expected=f"one of {SUPPORTED_INTENTS}",
                stage=stage,
            )

        object.__setattr__(
            self,
            "intent_confidence",
            _ensure_probability(
                self.intent_confidence,
                field_name="intent_confidence",
                stage=stage,
            ),
        )

        if not isinstance(self.entities, ExtractedEntities):
            raise InvalidFieldValueError(
                field_name="entities",
                field_value=self.entities,
                expected="ExtractedEntities",
                stage=stage,
            )

        object.__setattr__(
            self,
            "sub_intents",
            _ensure_list_of_strings(
                self.sub_intents,
                field_name="sub_intents",
                stage=stage,
                allow_empty=True,
                max_item_length=80,
            ),
        )


@dataclass(slots=True, frozen=True)
class AmbiguityAssessment:
    ambiguity_score: float = 0.0
    completeness_score: float = 0.0
    clarification_needed: bool = False
    missing_fields: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        stage = "ambiguity_assessment_validation"

        object.__setattr__(
            self,
            "ambiguity_score",
            _ensure_probability(
                self.ambiguity_score,
                field_name="ambiguity_score",
                stage=stage,
            ),
        )
        object.__setattr__(
            self,
            "completeness_score",
            _ensure_probability(
                self.completeness_score,
                field_name="completeness_score",
                stage=stage,
            ),
        )

        object.__setattr__(
            self,
            "missing_fields",
            _ensure_list_of_strings(
                self.missing_fields,
                field_name="missing_fields",
                stage=stage,
                allow_empty=True,
                max_item_length=80,
            ),
        )
        object.__setattr__(
            self,
            "reasons",
            _ensure_list_of_strings(
                self.reasons,
                field_name="reasons",
                stage=stage,
                allow_empty=True,
                max_item_length=200,
            ),
        )

        inferred_clarification_needed = (
            self.ambiguity_score >= CLARIFICATION_REQUIRED_THRESHOLD
            or self.completeness_score < HIGH_COMPLETENESS_THRESHOLD
            or len(self.missing_fields) > 0
        )

        if self.clarification_needed != inferred_clarification_needed:
            object.__setattr__(
                self,
                "clarification_needed",
                inferred_clarification_needed,
            )


# ============================================================
# Query rewriting and expansion schemas
# ============================================================

@dataclass(slots=True, frozen=True)
class RewrittenQueries:
    normalized_query: str
    standalone_query: str
    sparse_query: Optional[str] = None
    dense_query: Optional[str] = None
    multi_queries: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        stage = "rewritten_queries_validation"

        normalized_query = _ensure_non_empty_string(
            self.normalized_query,
            field_name="normalized_query",
            stage=stage,
            max_length=MAX_STANDALONE_QUERY_LENGTH,
        )
        standalone_query = _ensure_non_empty_string(
            self.standalone_query,
            field_name="standalone_query",
            stage=stage,
            max_length=MAX_STANDALONE_QUERY_LENGTH,
        )

        object.__setattr__(self, "normalized_query", normalized_query)
        object.__setattr__(self, "standalone_query", standalone_query)
        object.__setattr__(
            self,
            "sparse_query",
            _ensure_optional_string(
                self.sparse_query,
                field_name="sparse_query",
                stage=stage,
                max_length=MAX_STANDALONE_QUERY_LENGTH,
            ),
        )
        object.__setattr__(
            self,
            "dense_query",
            _ensure_optional_string(
                self.dense_query,
                field_name="dense_query",
                stage=stage,
                max_length=MAX_STANDALONE_QUERY_LENGTH,
            ),
        )
        object.__setattr__(
            self,
            "multi_queries",
            _ensure_list_of_strings(
                self.multi_queries,
                field_name="multi_queries",
                stage=stage,
                allow_empty=True,
                max_item_length=MAX_STANDALONE_QUERY_LENGTH,
            ),
        )


@dataclass(slots=True, frozen=True)
class RetrievalPlan:
    primary_strategy: str
    fallback_strategy: str = STRATEGY_FALLBACK
    requires_clarification: bool = False
    clarification_keys: list[str] = field(default_factory=list)
    api_ready: bool = False
    rag_ready: bool = False
    hybrid_ready: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        stage = "retrieval_plan_validation"

        if self.primary_strategy not in SUPPORTED_RETRIEVAL_STRATEGIES:
            raise InvalidFieldValueError(
                field_name="primary_strategy",
                field_value=self.primary_strategy,
                expected=f"one of {SUPPORTED_RETRIEVAL_STRATEGIES}",
                stage=stage,
            )

        if self.fallback_strategy not in SUPPORTED_RETRIEVAL_STRATEGIES:
            raise InvalidFieldValueError(
                field_name="fallback_strategy",
                field_value=self.fallback_strategy,
                expected=f"one of {SUPPORTED_RETRIEVAL_STRATEGIES}",
                stage=stage,
            )

        object.__setattr__(
            self,
            "clarification_keys",
            _ensure_list_of_strings(
                self.clarification_keys,
                field_name="clarification_keys",
                stage=stage,
                allow_empty=True,
                max_item_length=120,
            ),
        )

        if not isinstance(self.metadata, dict):
            raise InvalidFieldValueError(
                field_name="metadata",
                field_value=self.metadata,
                expected="a dictionary",
                stage=stage,
            )

        normalized_requires_clarification = (
            self.requires_clarification
            or self.primary_strategy == STRATEGY_CLARIFICATION
            or len(self.clarification_keys) > 0
        )

        object.__setattr__(
            self,
            "requires_clarification",
            normalized_requires_clarification,
        )


# ============================================================
# Final Step 1 output schema
# ============================================================

@dataclass(slots=True, frozen=True)
class Step1Result:
    query_id: str
    selected_language: str
    original_query: str
    query_profile: QueryProfile
    rewritten_queries: RewrittenQueries
    semantic_understanding: SemanticUnderstanding
    ambiguity_assessment: AmbiguityAssessment
    retrieval_plan: RetrievalPlan
    debug_info: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        stage = "step1_result_validation"

        query_id_cleaned = _ensure_non_empty_string(
            self.query_id,
            field_name="query_id",
            stage=stage,
            max_length=100,
        )

        original_query_cleaned = _ensure_non_empty_string(
            self.original_query,
            field_name="original_query",
            stage=stage,
            max_length=MAX_QUERY_LENGTH,
        )

        language_cleaned = _ensure_non_empty_string(
            self.selected_language,
            field_name="selected_language",
            stage=stage,
            max_length=10,
        )

        if language_cleaned not in SUPPORTED_INTERFACE_LANGUAGES:
            raise UnsupportedLanguageError(
                "Selected language in Step1Result is not supported.",
                stage=stage,
                details={
                    "selected_language": language_cleaned,
                    "supported_languages": SUPPORTED_INTERFACE_LANGUAGES,
                },
            )

        if not isinstance(self.query_profile, QueryProfile):
            raise InvalidFieldValueError(
                field_name="query_profile",
                field_value=self.query_profile,
                expected="QueryProfile",
                stage=stage,
            )

        if not isinstance(self.rewritten_queries, RewrittenQueries):
            raise InvalidFieldValueError(
                field_name="rewritten_queries",
                field_value=self.rewritten_queries,
                expected="RewrittenQueries",
                stage=stage,
            )

        if not isinstance(self.semantic_understanding, SemanticUnderstanding):
            raise InvalidFieldValueError(
                field_name="semantic_understanding",
                field_value=self.semantic_understanding,
                expected="SemanticUnderstanding",
                stage=stage,
            )

        if not isinstance(self.ambiguity_assessment, AmbiguityAssessment):
            raise InvalidFieldValueError(
                field_name="ambiguity_assessment",
                field_value=self.ambiguity_assessment,
                expected="AmbiguityAssessment",
                stage=stage,
            )

        if not isinstance(self.retrieval_plan, RetrievalPlan):
            raise InvalidFieldValueError(
                field_name="retrieval_plan",
                field_value=self.retrieval_plan,
                expected="RetrievalPlan",
                stage=stage,
            )

        if not isinstance(self.debug_info, dict):
            raise InvalidFieldValueError(
                field_name="debug_info",
                field_value=self.debug_info,
                expected="a dictionary",
                stage=stage,
            )

        object.__setattr__(self, "query_id", query_id_cleaned)
        object.__setattr__(self, "selected_language", language_cleaned)
        object.__setattr__(self, "original_query", original_query_cleaned)

    @property
    def needs_clarification(self) -> bool:
        return (
            self.ambiguity_assessment.clarification_needed
            or self.retrieval_plan.requires_clarification
        )

    @property
    def primary_strategy(self) -> str:
        return self.retrieval_plan.primary_strategy

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "selected_language": self.selected_language,
            "original_query": self.original_query,
            "query_profile": {
                "query_type": self.query_profile.query_type,
                "is_short_query": self.query_profile.is_short_query,
                "is_conversational": self.query_profile.is_conversational,
                "is_context_dependent": self.query_profile.is_context_dependent,
                "is_urgent": self.query_profile.is_urgent,
                "has_noise": self.query_profile.has_noise,
                "token_count_estimate": self.query_profile.token_count_estimate,
                "character_count": self.query_profile.character_count,
            },
            "rewritten_queries": {
                "normalized_query": self.rewritten_queries.normalized_query,
                "standalone_query": self.rewritten_queries.standalone_query,
                "sparse_query": self.rewritten_queries.sparse_query,
                "dense_query": self.rewritten_queries.dense_query,
                "multi_queries": self.rewritten_queries.multi_queries,
            },
            "semantic_understanding": {
                "domain": self.semantic_understanding.domain,
                "intent": self.semantic_understanding.intent,
                "intent_confidence": self.semantic_understanding.intent_confidence,
                "entities": self.semantic_understanding.entities.to_flat_dict(),
                "sub_intents": self.semantic_understanding.sub_intents,
            },
            "ambiguity_assessment": {
                "ambiguity_score": self.ambiguity_assessment.ambiguity_score,
                "completeness_score": self.ambiguity_assessment.completeness_score,
                "clarification_needed": self.ambiguity_assessment.clarification_needed,
                "missing_fields": self.ambiguity_assessment.missing_fields,
                "reasons": self.ambiguity_assessment.reasons,
            },
            "retrieval_plan": {
                "primary_strategy": self.retrieval_plan.primary_strategy,
                "fallback_strategy": self.retrieval_plan.fallback_strategy,
                "requires_clarification": self.retrieval_plan.requires_clarification,
                "clarification_keys": self.retrieval_plan.clarification_keys,
                "api_ready": self.retrieval_plan.api_ready,
                "rag_ready": self.retrieval_plan.rag_ready,
                "hybrid_ready": self.retrieval_plan.hybrid_ready,
                "metadata": self.retrieval_plan.metadata,
            },
            "debug_info": self.debug_info,
        }


# ============================================================
# Safe default factories for early pipeline usage
# ============================================================

def build_empty_step1_result(
    *,
    query_id: str,
    selected_language: str,
    original_query: str,
) -> Step1Result:
    return Step1Result(
        query_id=query_id,
        selected_language=selected_language,
        original_query=original_query,
        query_profile=QueryProfile(
            query_type=QUERY_TYPE_UNKNOWN,
            is_short_query=False,
            is_conversational=False,
            is_context_dependent=False,
            is_urgent=False,
            has_noise=False,
            token_count_estimate=0,
            character_count=len(original_query),
        ),
        rewritten_queries=RewrittenQueries(
            normalized_query=original_query,
            standalone_query=original_query,
            sparse_query=None,
            dense_query=None,
            multi_queries=[],
        ),
        semantic_understanding=SemanticUnderstanding(
            domain=DOMAIN_UNKNOWN,
            intent=INTENT_UNKNOWN,
            intent_confidence=0.0,
            entities=ExtractedEntities(),
            sub_intents=[],
        ),
        ambiguity_assessment=AmbiguityAssessment(
            ambiguity_score=1.0,
            completeness_score=0.0,
            clarification_needed=True,
            missing_fields=[],
            reasons=["Step 1 result initialized with default unknown state."],
        ),
        retrieval_plan=RetrievalPlan(
            primary_strategy=STRATEGY_CLARIFICATION,
            fallback_strategy=STRATEGY_FALLBACK,
            requires_clarification=True,
            clarification_keys=[],
            api_ready=False,
            rag_ready=False,
            hybrid_ready=False,
            metadata={},
        ),
        debug_info={},
    )