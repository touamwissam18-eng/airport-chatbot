from __future__ import annotations

from dataclasses import dataclass

from app.core.constants import SUPPORTED_INTERFACE_LANGUAGES
from app.core.exceptions import (
    InvalidFieldValueError,
    UnsupportedLanguageError,
)
from app.step1.schemas import Step1Input


@dataclass(slots=True, frozen=True)
class LanguageValidationResult:
    final_language: str
    is_supported: bool
    normalization_applied: bool


class LanguageValidator:
    """
    Strict validator for UI-selected language.
    The language is selected by the user from the interface,
    not typed as free text.
    """

    STAGE_NAME = "language_validation"

    @classmethod
    def validate(cls, step_input: Step1Input) -> LanguageValidationResult:
        raw_language = step_input.selected_language

        if not isinstance(raw_language, str):
            raise InvalidFieldValueError(
                field_name="selected_language",
                field_value=raw_language,
                expected="string",
                stage=cls.STAGE_NAME,
            )

        normalized_language = raw_language.strip().lower()
        normalization_applied = normalized_language != raw_language

        if normalized_language not in SUPPORTED_INTERFACE_LANGUAGES:
            raise UnsupportedLanguageError(
                "Selected language is not supported.",
                stage=cls.STAGE_NAME,
                details={
                    "provided": normalized_language,
                    "supported": SUPPORTED_INTERFACE_LANGUAGES,
                },
            )

        return LanguageValidationResult(
            final_language=normalized_language,
            is_supported=True,
            normalization_applied=normalization_applied,
        )