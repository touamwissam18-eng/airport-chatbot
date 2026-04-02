from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Final

from app.core.constants import (
    COMMON_AIRLINE_ALIASES,
    EMPTY_TEXT,
)
from app.core.exceptions import InvalidFieldValueError, NormalizationError
from app.step1.schemas import QueryProfile, Step1Input


# ============================================================
# Result schema
# ============================================================

@dataclass(slots=True, frozen=True)
class NormalizationResult:
    original_query: str
    normalized_query: str
    language: str
    replacements: list[str] = field(default_factory=list)
    noise_reduction_applied: bool = False
    airline_alias_resolved: bool = False
    date_time_normalization_applied: bool = False
    abbreviation_expansion_applied: bool = False


# ============================================================
# Normalizer
# ============================================================

class QueryNormalizer:
    """
    Advanced but safe query normalizer for Step 1.

    Goals:
    - clean noise
    - standardize formatting
    - normalize airport/business expressions
    - preserve the original intent
    - avoid hallucinating missing information
    """

    STAGE_NAME: Final[str] = "normalization"

    MULTISPACE_REGEX: Final[re.Pattern[str]] = re.compile(r"\s+")
    FLIGHT_NUMBER_REGEX: Final[re.Pattern[str]] = re.compile(
        r"\b([A-Za-z]{2})\s*[-]?\s*(\d{2,4})\b",
        re.UNICODE,
    )
    TERMINAL_REGEX: Final[re.Pattern[str]] = re.compile(
        r"\b(?:t|term|terminal)\s*[-]?\s*(\d+)\b",
        re.IGNORECASE | re.UNICODE,
    )
    GATE_REGEX: Final[re.Pattern[str]] = re.compile(
        r"\b(?:gate|porte)\s*[-]?\s*([a-zA-Z]?\d{1,3})\b",
        re.IGNORECASE | re.UNICODE,
    )

    SAFE_ABBREVIATIONS: Final[dict[str, str]] = {
        "svp": "s'il vous plaît",
        "stp": "s'il te plaît",
        "pr": "pour",
        "pq": "pourquoi",
        "wifi": "wifi",
    }

    SAFE_ABBREVIATIONS_EN: Final[dict[str, str]] = {
        "pls": "please",
        "asap": "as soon as possible",
        "wifi": "wifi",
    }

    SAFE_ABBREVIATIONS_AR: Final[dict[str, str]] = {
        # garder très conservateur ici
    }

    @classmethod
    def normalize(
        cls,
        step_input: Step1Input,
        query_profile: QueryProfile,
    ) -> NormalizationResult:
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

        original_query = step_input.user_query
        selected_language = step_input.selected_language

        working_query = original_query
        replacements: list[str] = []

        # 1. Unicode cleanup
        cleaned_query = cls._normalize_unicode(working_query)

        # 2. Whitespace cleanup
        whitespace_cleaned = cls._normalize_whitespace(cleaned_query)
        noise_reduction_applied = whitespace_cleaned != original_query
        working_query = whitespace_cleaned

        # 3. Safe punctuation cleanup
        punct_cleaned = cls._normalize_punctuation(working_query)
        if punct_cleaned != working_query:
            noise_reduction_applied = True
            replacements.append("punctuation_cleanup")
        working_query = punct_cleaned

        # 4. Flight number normalization
        flight_cleaned, flight_changed = cls._normalize_flight_numbers(working_query)
        if flight_changed:
            replacements.append("flight_number_normalization")
        working_query = flight_cleaned

        # 5. Terminal normalization
        terminal_cleaned, terminal_changed = cls._normalize_terminals(working_query)
        if terminal_changed:
            replacements.append("terminal_normalization")
        working_query = terminal_cleaned

        # 6. Gate normalization
        gate_cleaned, gate_changed = cls._normalize_gates(working_query)
        if gate_changed:
            replacements.append("gate_normalization")
        working_query = gate_cleaned

        # 7. Airline alias normalization
        airline_cleaned, airline_changed = cls._normalize_airline_aliases(working_query)
        if airline_changed:
            replacements.append("airline_alias_normalization")
        working_query = airline_cleaned

        # 8. Safe abbreviation expansion (language-aware)
        abbrev_cleaned, abbrev_changed = cls._expand_safe_abbreviations(
            working_query,
            selected_language,
        )
        if abbrev_changed:
            replacements.append("abbreviation_expansion")
        working_query = abbrev_cleaned

        # 9. Light date/time normalization
        datetime_cleaned, datetime_changed = cls._normalize_light_datetime_expressions(
            working_query,
            selected_language,
        )
        if datetime_changed:
            replacements.append("datetime_normalization")
        working_query = datetime_cleaned

        # 10. Final whitespace cleanup
        final_query = cls._normalize_whitespace(working_query)

        if not final_query:
            raise NormalizationError(
                "Normalized query is empty after processing.",
                stage=cls.STAGE_NAME,
                details={
                    "original_query": original_query,
                },
            )

        return NormalizationResult(
            original_query=original_query,
            normalized_query=final_query,
            language=selected_language,
            replacements=replacements,
            noise_reduction_applied=noise_reduction_applied,
            airline_alias_resolved=airline_changed,
            date_time_normalization_applied=datetime_changed,
            abbreviation_expansion_applied=abbrev_changed,
        )

    # ========================================================
    # Internal normalization helpers
    # ========================================================

    @classmethod
    def _normalize_unicode(cls, text: str) -> str:
        if not isinstance(text, str):
            raise InvalidFieldValueError(
                field_name="text",
                field_value=text,
                expected="string",
                stage=cls.STAGE_NAME,
            )
        return unicodedata.normalize("NFKC", text)

    @classmethod
    def _normalize_whitespace(cls, text: str) -> str:
        return cls.MULTISPACE_REGEX.sub(" ", text).strip()

    @classmethod
    def _normalize_punctuation(cls, text: str) -> str:
        # réduire la répétition excessive sans supprimer toute ponctuation utile
        text = re.sub(r"[!?]{2,}", "?", text)
        text = re.sub(r"\.{3,}", "...", text)
        text = re.sub(r"\s+([,.;:!?])", r"\1", text)
        text = re.sub(r"([,.;:!?])([^\s])", r"\1 \2", text)
        return text.strip()

    @classmethod
    def _normalize_flight_numbers(cls, text: str) -> tuple[str, bool]:
        changed = False

        def repl(match: re.Match[str]) -> str:
            nonlocal changed
            airline_code = match.group(1).upper()
            flight_number = match.group(2)
            normalized = f"{airline_code}{flight_number}"
            if normalized != match.group(0):
                changed = True
            return normalized

        normalized_text = cls.FLIGHT_NUMBER_REGEX.sub(repl, text)
        return normalized_text, changed

    @classmethod
    def _normalize_terminals(cls, text: str) -> tuple[str, bool]:
        changed = False

        def repl(match: re.Match[str]) -> str:
            nonlocal changed
            terminal_number = match.group(1)
            normalized = f"terminal {terminal_number}"
            if match.group(0).lower() != normalized:
                changed = True
            return normalized

        normalized_text = cls.TERMINAL_REGEX.sub(repl, text)
        return normalized_text, changed

    @classmethod
    def _normalize_gates(cls, text: str) -> tuple[str, bool]:
        changed = False

        def repl(match: re.Match[str]) -> str:
            nonlocal changed
            gate_value = match.group(1).upper()
            raw = match.group(0)
            if raw.lower().startswith("porte"):
                normalized = f"porte {gate_value}"
            else:
                normalized = f"gate {gate_value}"

            if raw != normalized:
                changed = True
            return normalized

        normalized_text = cls.GATE_REGEX.sub(repl, text)
        return normalized_text, changed

    @classmethod
    def _normalize_airline_aliases(cls, text: str) -> tuple[str, bool]:
        changed = False
        normalized_text = text

        for canonical_name, aliases in COMMON_AIRLINE_ALIASES.items():
            for alias in aliases:
                pattern = re.compile(rf"\b{re.escape(alias)}\b", re.IGNORECASE | re.UNICODE)
                if pattern.search(normalized_text):
                    replacement = canonical_name.replace("_", " ")
                    normalized_text_new = pattern.sub(replacement, normalized_text)
                    if normalized_text_new != normalized_text:
                        changed = True
                        normalized_text = normalized_text_new

        return normalized_text, changed

    @classmethod
    def _expand_safe_abbreviations(
        cls,
        text: str,
        language: str,
    ) -> tuple[str, bool]:
        changed = False

        if language == "fr":
            abbreviations = cls.SAFE_ABBREVIATIONS
        elif language == "en":
            abbreviations = cls.SAFE_ABBREVIATIONS_EN
        elif language == "ar":
            abbreviations = cls.SAFE_ABBREVIATIONS_AR
        else:
            abbreviations = {}

        normalized_text = text
        for short_form, expanded_form in abbreviations.items():
            pattern = re.compile(rf"\b{re.escape(short_form)}\b", re.IGNORECASE | re.UNICODE)
            normalized_text_new = pattern.sub(expanded_form, normalized_text)
            if normalized_text_new != normalized_text:
                changed = True
                normalized_text = normalized_text_new

        return normalized_text, changed

    @classmethod
    def _normalize_light_datetime_expressions(
        cls,
        text: str,
        language: str,
    ) -> tuple[str, bool]:
        changed = False
        normalized_text = text

        replacements_by_language: dict[str, dict[str, str]] = {
            "fr": {
                "pr demain": "pour demain",
                "dem1": "demain",
                "auj": "aujourd'hui",
            },
            "en": {
                "tmrw": "tomorrow",
                "tomrw": "tomorrow",
                "tdy": "today",
            },
            "ar": {},
        }

        replacements = replacements_by_language.get(language, {})

        for raw, normalized in replacements.items():
            pattern = re.compile(rf"\b{re.escape(raw)}\b", re.IGNORECASE | re.UNICODE)
            normalized_text_new = pattern.sub(normalized, normalized_text)
            if normalized_text_new != normalized_text:
                changed = True
                normalized_text = normalized_text_new

        return normalized_text, changed