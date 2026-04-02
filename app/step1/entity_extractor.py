from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Final

from app.core.constants import (
    COMMON_AIRLINE_ALIASES,
    COMMON_AIRPORT_SERVICES,
    INTENT_FIND_LOCATION,
    INTENT_FIND_SERVICE,
    INTENT_FLIGHT_DELAY,
    INTENT_FLIGHT_GATE,
    INTENT_FLIGHT_STATUS,
    INTENT_FLIGHT_TERMINAL,
    INTENT_FLIGHT_TIME,
)
from app.core.exceptions import (
    EntityExtractionError,
    InvalidFieldValueError,
)
from app.step1.schemas import (
    ExtractedEntities,
    RewrittenQueries,
    SemanticUnderstanding,
    Step1Input,
)


@dataclass(slots=True, frozen=True)
class EntityExtractionDiagnostics:
    text_used: str
    extracted_fields: dict[str, str]
    missing_fields: list[str]
    confidence_score: float
    rules_triggered: list[str] = field(default_factory=list)


class EntityExtractor:
    """
    Conservative rule-based entity extractor.

    Goals:
    - extract only explicit entities
    - never invent missing facts
    - support airport/business entities used by downstream routing
    """

    STAGE_NAME: Final[str] = "entity_extraction"

    FLIGHT_REGEX: Final[re.Pattern[str]] = re.compile(
        r"\b([A-Z]{2}\s?\d{2,4})\b",
        re.IGNORECASE | re.UNICODE,
    )

    TERMINAL_REGEX: Final[re.Pattern[str]] = re.compile(
        r"\b(?:terminal|term|t)\s*[-]?\s*(\d)\b",
        re.IGNORECASE | re.UNICODE,
    )

    GATE_REGEX: Final[re.Pattern[str]] = re.compile(
        r"\b(?:gate|porte)\s+([A-Z]?\d{1,3})\b",
        re.IGNORECASE | re.UNICODE,
    )

    TIME_REGEX: Final[re.Pattern[str]] = re.compile(
        r"\b(\d{1,2}[:h]\d{2}|\d{1,2}\s?(?:am|pm))\b",
        re.IGNORECASE | re.UNICODE,
    )

    DATE_PATTERNS: Final[tuple[str, ...]] = (
        "today",
        "tomorrow",
        "demain",
        "aujourd'hui",
        "ce soir",
        "tonight",
        "غدوة",
        "اليوم",
    )

    BAGGAGE_TYPES: Final[tuple[str, ...]] = (
        "bagage cabine",
        "bagage en soute",
        "carry-on",
        "carry on",
        "checked baggage",
        "hand baggage",
        "cabine",
        "soute",
        "checked",
    )

    DOCUMENT_TYPES: Final[tuple[str, ...]] = (
        "boarding pass",
        "carte d'embarquement",
        "identity card",
        "pièce d'identité",
        "id card",
        "passport",
        "passeport",
        "visa",
    )

    # Canonical service labels used in ExtractedEntities.service
    SERVICE_SYNONYMS: Final[dict[str, tuple[str, ...]]] = {
        "pharmacy": ("pharmacy", "pharmacie"),
        "wifi": ("wifi", "wi-fi", "internet"),
        "prayer room": ("prayer room", "salle de prière"),
        "restaurant": ("restaurant",),
        "cafe": ("cafe", "café"),
        "toilets": ("toilets", "toilette", "toilettes", "wc", "restrooms"),
        "information desk": ("information desk", "bureau d'information", "information"),
        "lounge": ("lounge",),
        "baggage claim": ("baggage claim", "récupération des bagages"),
        "check-in": ("check-in", "check in", "enregistrement"),
        "security": ("security", "sécurité"),
        "customs": ("customs", "douane", "douanes"),
        "parking": ("parking",),
        "atm": ("atm", "distributeur"),
        "currency exchange": ("currency exchange", "change", "bureau de change"),
        "duty free": ("duty free",),
        "gate": ("gate", "porte"),
        "terminal": ("terminal",),
    }

    AIRLINE_KEYWORDS: Final[tuple[str, ...]] = tuple(
        canonical_name.replace("_", " ")
        for canonical_name in COMMON_AIRLINE_ALIASES.keys()
    )

    SERVICE_KEYWORDS: Final[tuple[str, ...]] = tuple(
        keyword.lower() for keyword in COMMON_AIRPORT_SERVICES
    )

    @classmethod
    def extract(
        cls,
        step_input: Step1Input,
        semantic: SemanticUnderstanding,
        rewritten: RewrittenQueries,
    ) -> tuple[ExtractedEntities, EntityExtractionDiagnostics]:
        cls._validate_inputs(
            step_input=step_input,
            semantic=semantic,
            rewritten=rewritten,
        )

        text = rewritten.standalone_query.strip()
        if not text:
            raise EntityExtractionError(
                "Standalone query is empty and cannot be used for entity extraction.",
                stage=cls.STAGE_NAME,
            )

        lowered_text = text.lower()
        extracted: dict[str, str] = {}
        rules_triggered: list[str] = []

        flight_match = cls.FLIGHT_REGEX.search(text.upper())
        if flight_match:
            extracted["flight_number"] = flight_match.group(1).replace(" ", "").upper()
            rules_triggered.append("flight_regex")

        airline_value = cls._extract_airline(lowered_text)
        if airline_value is not None:
            extracted["airline"] = airline_value
            rules_triggered.append("airline_keyword")

        terminal_match = cls.TERMINAL_REGEX.search(lowered_text)
        if terminal_match:
            extracted["terminal"] = f"terminal {terminal_match.group(1)}"
            rules_triggered.append("terminal_regex")

        gate_match = cls.GATE_REGEX.search(text)
        if gate_match:
            extracted["gate"] = gate_match.group(1).upper()
            rules_triggered.append("gate_regex")

        date_value = cls._extract_first_matching_pattern(lowered_text, cls.DATE_PATTERNS)
        if date_value is not None:
            extracted["date"] = date_value
            rules_triggered.append("date_pattern")

        time_match = cls.TIME_REGEX.search(lowered_text)
        if time_match:
            extracted["time"] = time_match.group(1).strip()
            rules_triggered.append("time_regex")

        baggage_value = cls._extract_first_matching_pattern(lowered_text, cls.BAGGAGE_TYPES)
        if baggage_value is not None:
            extracted["baggage_type"] = baggage_value
            rules_triggered.append("baggage_pattern")

        document_value = cls._extract_first_matching_pattern(lowered_text, cls.DOCUMENT_TYPES)
        if document_value is not None:
            extracted["document_type"] = document_value
            rules_triggered.append("document_pattern")

        service_value = cls._extract_service(lowered_text)
        if service_value is not None:
            extracted["service"] = service_value
            rules_triggered.append("service_pattern")

        missing_fields = cls._derive_missing_fields(
            semantic=semantic,
            extracted=extracted,
        )

        confidence = cls._compute_confidence(
            semantic=semantic,
            extracted=extracted,
            missing_fields=missing_fields,
        )

        entities = ExtractedEntities(
            flight_number=extracted.get("flight_number"),
            airline=extracted.get("airline"),
            origin=extracted.get("origin"),
            destination=extracted.get("destination"),
            date=extracted.get("date"),
            time=extracted.get("time"),
            terminal=extracted.get("terminal"),
            gate=extracted.get("gate"),
            service=extracted.get("service"),
            baggage_type=extracted.get("baggage_type"),
            document_type=extracted.get("document_type"),
            raw_entities={
                key: value
                for key, value in extracted.items()
                if key not in {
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
                }
            },
        )

        diagnostics = EntityExtractionDiagnostics(
            text_used=text,
            extracted_fields=extracted,
            missing_fields=missing_fields,
            confidence_score=confidence,
            rules_triggered=rules_triggered,
        )

        return entities, diagnostics

    @classmethod
    def _validate_inputs(
        cls,
        *,
        step_input: Step1Input,
        semantic: SemanticUnderstanding,
        rewritten: RewrittenQueries,
    ) -> None:
        if not isinstance(step_input, Step1Input):
            raise InvalidFieldValueError(
                field_name="step_input",
                field_value=step_input,
                expected="Step1Input",
                stage=cls.STAGE_NAME,
            )

        if not isinstance(semantic, SemanticUnderstanding):
            raise InvalidFieldValueError(
                field_name="semantic",
                field_value=semantic,
                expected="SemanticUnderstanding",
                stage=cls.STAGE_NAME,
            )

        if not isinstance(rewritten, RewrittenQueries):
            raise InvalidFieldValueError(
                field_name="rewritten",
                field_value=rewritten,
                expected="RewrittenQueries",
                stage=cls.STAGE_NAME,
            )

    @classmethod
    def _extract_first_matching_pattern(
        cls,
        lowered_text: str,
        patterns: tuple[str, ...],
    ) -> str | None:
        for pattern in patterns:
            if pattern in lowered_text:
                return pattern
        return None

    @classmethod
    def _extract_airline(
        cls,
        lowered_text: str,
    ) -> str | None:
        for airline in cls.AIRLINE_KEYWORDS:
            if airline in lowered_text:
                return airline

        for canonical_name, aliases in COMMON_AIRLINE_ALIASES.items():
            for alias in aliases:
                if alias.lower() in lowered_text:
                    return canonical_name.replace("_", " ")

        return None

    @classmethod
    def _extract_service(
        cls,
        lowered_text: str,
    ) -> str | None:
        # Prefer explicit multilingual synonyms first
        for canonical_service, variants in sorted(
            cls.SERVICE_SYNONYMS.items(),
            key=lambda item: max(len(v) for v in item[1]),
            reverse=True,
        ):
            for variant in variants:
                if variant in lowered_text:
                    return canonical_service

        # Fallback to common services list as-is
        for service in sorted(cls.SERVICE_KEYWORDS, key=len, reverse=True):
            if service in lowered_text:
                return service

        return None

    @classmethod
    def _derive_missing_fields(
        cls,
        *,
        semantic: SemanticUnderstanding,
        extracted: dict[str, str],
    ) -> list[str]:
        missing_fields: list[str] = []
        intent = semantic.intent

        if intent in {
            INTENT_FLIGHT_GATE,
            INTENT_FLIGHT_TERMINAL,
            INTENT_FLIGHT_STATUS,
            INTENT_FLIGHT_DELAY,
            INTENT_FLIGHT_TIME,
        } and "flight_number" not in extracted:
            missing_fields.append("flight_number")

        if intent in {INTENT_FIND_SERVICE, INTENT_FIND_LOCATION} and "service" not in extracted:
            missing_fields.append("service")

        return missing_fields

    @classmethod
    def _compute_confidence(
        cls,
        *,
        semantic: SemanticUnderstanding,
        extracted: dict[str, str],
        missing_fields: list[str],
    ) -> float:
        confidence = 0.0

        confidence += min(len(extracted) * 0.12, 0.36)

        if "flight_number" in extracted:
            confidence += 0.35

        if "gate" in extracted or "terminal" in extracted:
            confidence += 0.12

        if "service" in extracted:
            confidence += 0.20

        if "date" in extracted or "time" in extracted:
            confidence += 0.08

        confidence += min(semantic.intent_confidence * 0.15, 0.15)

        if missing_fields:
            confidence -= min(len(missing_fields) * 0.15, 0.30)

        return max(0.0, min(confidence, 1.0))