from __future__ import annotations

from typing import Final


# ============================================================
# Project metadata
# ============================================================

PROJECT_NAME: Final[str] = "Airport Assistant"
PROJECT_VERSION: Final[str] = "1.0.0"
PROJECT_STAGE: Final[str] = "step_1_query_understanding"


# ============================================================
# Supported user interface languages
# ============================================================

LANGUAGE_FRENCH: Final[str] = "fr"
LANGUAGE_ENGLISH: Final[str] = "en"
LANGUAGE_ARABIC: Final[str] = "ar"
LANGUAGE_MIXED: Final[str] = "mixed"
LANGUAGE_UNKNOWN: Final[str] = "unknown"

SUPPORTED_INTERFACE_LANGUAGES: Final[tuple[str, ...]] = (
    LANGUAGE_FRENCH,
    LANGUAGE_ENGLISH,
    LANGUAGE_ARABIC,
)

SUPPORTED_INTERNAL_LANGUAGES: Final[tuple[str, ...]] = (
    LANGUAGE_FRENCH,
    LANGUAGE_ENGLISH,
    LANGUAGE_ARABIC,
    LANGUAGE_MIXED,
    LANGUAGE_UNKNOWN,
)

DEFAULT_USER_LANGUAGE: Final[str] = LANGUAGE_FRENCH
DEFAULT_LANGUAGE_CONFIDENCE: Final[float] = 0.0


# ============================================================
# Input validation and query limits
# ============================================================

MAX_QUERY_LENGTH: Final[int] = 500
MIN_QUERY_LENGTH: Final[int] = 1

MAX_SESSION_HISTORY_MESSAGES: Final[int] = 10
MAX_STANDALONE_QUERY_LENGTH: Final[int] = 800
MAX_REWRITTEN_QUERY_VARIANTS: Final[int] = 6
MAX_MULTI_QUERY_EXPANSIONS: Final[int] = 5

MAX_ENTITY_VALUE_LENGTH: Final[int] = 120
MAX_SERVICE_NAME_LENGTH: Final[int] = 100


# ============================================================
# Confidence thresholds
# ============================================================

MIN_INTENT_CONFIDENCE: Final[float] = 0.45
HIGH_INTENT_CONFIDENCE: Final[float] = 0.80

MIN_ENTITY_CONFIDENCE: Final[float] = 0.40
HIGH_ENTITY_CONFIDENCE: Final[float] = 0.85

LOW_AMBIGUITY_THRESHOLD: Final[float] = 0.30
HIGH_AMBIGUITY_THRESHOLD: Final[float] = 0.70

LOW_COMPLETENESS_THRESHOLD: Final[float] = 0.35
HIGH_COMPLETENESS_THRESHOLD: Final[float] = 0.80

CLARIFICATION_REQUIRED_THRESHOLD: Final[float] = 0.60


# ============================================================
# Query profiling categories
# ============================================================

QUERY_TYPE_KEYWORD: Final[str] = "keyword"
QUERY_TYPE_NATURAL: Final[str] = "natural"
QUERY_TYPE_FRAGMENT: Final[str] = "fragment"
QUERY_TYPE_CONTEXTUAL: Final[str] = "contextual"
QUERY_TYPE_URGENT: Final[str] = "urgent"
QUERY_TYPE_UNKNOWN: Final[str] = "unknown"

SUPPORTED_QUERY_TYPES: Final[tuple[str, ...]] = (
    QUERY_TYPE_KEYWORD,
    QUERY_TYPE_NATURAL,
    QUERY_TYPE_FRAGMENT,
    QUERY_TYPE_CONTEXTUAL,
    QUERY_TYPE_URGENT,
    QUERY_TYPE_UNKNOWN,
)


# ============================================================
# Domain categories
# ============================================================

DOMAIN_FLIGHT: Final[str] = "flight"
DOMAIN_DOCUMENTATION: Final[str] = "documentation"
DOMAIN_AIRPORT_NAVIGATION: Final[str] = "airport_navigation"
DOMAIN_AIRPORT_SERVICE: Final[str] = "airport_service"
DOMAIN_SMALL_TALK: Final[str] = "small_talk"
DOMAIN_SECURITY_POLICY: Final[str] = "security_policy"
DOMAIN_BAGGAGE_POLICY: Final[str] = "baggage_policy"
DOMAIN_UNKNOWN: Final[str] = "unknown"

SUPPORTED_DOMAINS: Final[tuple[str, ...]] = (
    DOMAIN_FLIGHT,
    DOMAIN_DOCUMENTATION,
    DOMAIN_AIRPORT_NAVIGATION,
    DOMAIN_AIRPORT_SERVICE,
    DOMAIN_SMALL_TALK,
    DOMAIN_SECURITY_POLICY,
    DOMAIN_BAGGAGE_POLICY,
    DOMAIN_UNKNOWN,
)


# ============================================================
# Intent categories
# ============================================================

INTENT_FLIGHT_STATUS: Final[str] = "flight_status"
INTENT_FLIGHT_GATE: Final[str] = "flight_gate"
INTENT_FLIGHT_TERMINAL: Final[str] = "flight_terminal"
INTENT_FLIGHT_DELAY: Final[str] = "flight_delay"
INTENT_FLIGHT_TIME: Final[str] = "flight_time"

INTENT_BAGGAGE_RULES: Final[str] = "baggage_rules"
INTENT_PROHIBITED_ITEMS: Final[str] = "prohibited_items"
INTENT_LIQUID_RULES: Final[str] = "liquid_rules"
INTENT_DOCUMENT_REQUIREMENTS: Final[str] = "document_requirements"

INTENT_FIND_SERVICE: Final[str] = "find_service"
INTENT_FIND_LOCATION: Final[str] = "find_location"
INTENT_WAYFINDING: Final[str] = "wayfinding"

INTENT_SMALL_TALK: Final[str] = "small_talk"
INTENT_GREETING: Final[str] = "greeting"
INTENT_THANKS: Final[str] = "thanks"

INTENT_CLARIFICATION: Final[str] = "clarification"
INTENT_UNKNOWN: Final[str] = "unknown"

SUPPORTED_INTENTS: Final[tuple[str, ...]] = (
    INTENT_FLIGHT_STATUS,
    INTENT_FLIGHT_GATE,
    INTENT_FLIGHT_TERMINAL,
    INTENT_FLIGHT_DELAY,
    INTENT_FLIGHT_TIME,
    INTENT_BAGGAGE_RULES,
    INTENT_PROHIBITED_ITEMS,
    INTENT_LIQUID_RULES,
    INTENT_DOCUMENT_REQUIREMENTS,
    INTENT_FIND_SERVICE,
    INTENT_FIND_LOCATION,
    INTENT_WAYFINDING,
    INTENT_SMALL_TALK,
    INTENT_GREETING,
    INTENT_THANKS,
    INTENT_CLARIFICATION,
    INTENT_UNKNOWN,
)


# ============================================================
# Retrieval strategies
# ============================================================

STRATEGY_DIRECT_API: Final[str] = "direct_api"
STRATEGY_DIRECT_RAG: Final[str] = "direct_rag"
STRATEGY_HYBRID_SEARCH: Final[str] = "hybrid_search"
STRATEGY_QUERY2DOC: Final[str] = "query2doc"
STRATEGY_HYDE: Final[str] = "hyde"
STRATEGY_RAG_FUSION: Final[str] = "rag_fusion"
STRATEGY_CLARIFICATION: Final[str] = "clarification"
STRATEGY_FALLBACK: Final[str] = "fallback"

SUPPORTED_RETRIEVAL_STRATEGIES: Final[tuple[str, ...]] = (
    STRATEGY_DIRECT_API,
    STRATEGY_DIRECT_RAG,
    STRATEGY_HYBRID_SEARCH,
    STRATEGY_QUERY2DOC,
    STRATEGY_HYDE,
    STRATEGY_RAG_FUSION,
    STRATEGY_CLARIFICATION,
    STRATEGY_FALLBACK,
)


# ============================================================
# Pipeline stage names
# ============================================================

STAGE_LANGUAGE_VALIDATION: Final[str] = "language_validation"
STAGE_QUERY_PROFILING: Final[str] = "query_profiling"
STAGE_NORMALIZATION: Final[str] = "normalization"
STAGE_REWRITING: Final[str] = "rewriting"
STAGE_INTENT_CLASSIFICATION: Final[str] = "intent_classification"
STAGE_ENTITY_EXTRACTION: Final[str] = "entity_extraction"
STAGE_AMBIGUITY_ANALYSIS: Final[str] = "ambiguity_analysis"
STAGE_STRATEGY_SELECTION: Final[str] = "strategy_selection"
STAGE_RETRIEVAL_PLAN_BUILDING: Final[str] = "retrieval_plan_building"


# ============================================================
# Special tokens / placeholders
# ============================================================

UNKNOWN_VALUE: Final[str] = "unknown"
EMPTY_TEXT: Final[str] = ""
NOT_AVAILABLE: Final[str] = "n/a"


# ============================================================
# Flight / airport entity patterns
# ============================================================

COMMON_AIRLINE_ALIASES: Final[dict[str, tuple[str, ...]]] = {
    "air_algerie": (
        "air algérie",
        "air algerie",
        "ah",
        "airalgerie",
    ),
    "air_france": (
        "air france",
        "af",
    ),
    "emirates": (
        "emirates",
        "ek",
    ),
    "qatar_airways": (
        "qatar airways",
        "qatar",
        "qr",
    ),
    "lufthansa": (
        "lufthansa",
        "lh",
    ),
    "royal_air_maroc": (
        "royal air maroc",
        "ram",
        "at",
    ),
    "turkish_airlines": (
        "turkish airlines",
        "turkish",
        "tk",
    ),
}

COMMON_AIRPORT_SERVICES: Final[tuple[str, ...]] = (
    "wifi",
    "prayer room",
    "salle de prière",
    "toilets",
    "restrooms",
    "information desk",
    "lounge",
    "baggage claim",
    "check-in",
    "security",
    "customs",
    "parking",
    "pharmacy",
    "restaurant",
    "cafe",
    "atm",
    "currency exchange",
    "duty free",
    "gate",
    "terminal",
)

COMMON_URGENT_KEYWORDS: Final[tuple[str, ...]] = (
    "urgent",
    "vite",
    "rapidement",
    "maintenant",
    "asap",
    "help",
    "aide",
    "emergency",
)

COMMON_CONTEXTUAL_REFERENCES: Final[tuple[str, ...]] = (
    "et",
    "et demain",
    "et la porte",
    "et le terminal",
    "what about",
    "and tomorrow",
    "and the gate",
    "و",
    "وماذا",
    "غدوة",
)

COMMON_SMALL_TALK_KEYWORDS: Final[tuple[str, ...]] = (
    "bonjour",
    "salut",
    "hello",
    "hi",
    "merci",
    "thank you",
    "thanks",
    "salam",
    "السلام",
)


# ============================================================
# Clarification messages keys
# ============================================================

CLARIFICATION_MISSING_FLIGHT_NUMBER: Final[str] = "missing_flight_number"
CLARIFICATION_MISSING_DATE: Final[str] = "missing_date"
CLARIFICATION_MISSING_AIRLINE: Final[str] = "missing_airline"
CLARIFICATION_MISSING_SERVICE_NAME: Final[str] = "missing_service_name"
CLARIFICATION_CONTEXT_REQUIRED: Final[str] = "context_required"


# ============================================================
# Logging keys
# ============================================================

LOG_FIELD_QUERY_ID: Final[str] = "query_id"
LOG_FIELD_LANGUAGE: Final[str] = "language"
LOG_FIELD_STAGE: Final[str] = "stage"
LOG_FIELD_DOMAIN: Final[str] = "domain"
LOG_FIELD_INTENT: Final[str] = "intent"
LOG_FIELD_STRATEGY: Final[str] = "strategy"
LOG_FIELD_CONFIDENCE: Final[str] = "confidence"
LOG_FIELD_AMBIGUITY: Final[str] = "ambiguity_score"
LOG_FIELD_COMPLETENESS: Final[str] = "completeness_score"