from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(slots=True)
class ErrorContext:
    stage: str
    message: str
    details: Optional[dict[str, Any]] = None


class AirportAssistantError(Exception):
    """
    Base exception for the Airport Assistant project.
    All project-specific exceptions should inherit from this class.
    """

    def __init__(
        self,
        message: str,
        *,
        stage: str = "unknown",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.stage = stage
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "stage": self.stage,
            "details": self.details,
        }

    def __str__(self) -> str:
        if not self.details:
            return f"[{self.stage}] {self.message}"
        return f"[{self.stage}] {self.message} | details={self.details}"


class ConfigurationError(AirportAssistantError):
    """Raised when application configuration is invalid or incomplete."""


class EnvironmentVariableError(ConfigurationError):
    """Raised when a required environment variable is missing or invalid."""


class ValidationError(AirportAssistantError):
    """Raised when input validation fails."""


class UnsupportedLanguageError(ValidationError):
    """Raised when the user-selected language is not supported."""


class QueryValidationError(ValidationError):
    """Raised when the user query is empty, too long, or malformed."""


class SessionContextError(ValidationError):
    """Raised when the session context is invalid."""


class ProcessingError(AirportAssistantError):
    """Raised when a pipeline processing step fails."""


class NormalizationError(ProcessingError):
    """Raised when query normalization fails."""


class RewritingError(ProcessingError):
    """Raised when conversational query rewriting fails."""


class IntentClassificationError(ProcessingError):
    """Raised when intent classification fails."""


class EntityExtractionError(ProcessingError):
    """Raised when entity extraction fails."""


class AmbiguityAnalysisError(ProcessingError):
    """Raised when ambiguity/completeness analysis fails."""


class StrategySelectionError(ProcessingError):
    """Raised when retrieval strategy selection fails."""


class RetrievalPlanError(ProcessingError):
    """Raised when retrieval plan building fails."""


class ExternalServiceError(AirportAssistantError):
    """Raised when an external dependency fails."""


class LLMServiceError(ExternalServiceError):
    """Raised when the LLM service fails."""


class EmbeddingServiceError(ExternalServiceError):
    """Raised when the embedding model/service fails."""


class VectorStoreError(ExternalServiceError):
    """Raised when vector database access fails."""


class FlightAPIError(ExternalServiceError):
    """Raised when the flight API fails."""


class DocumentStoreError(ExternalServiceError):
    """Raised when document storage access fails."""


class SafetyPolicyError(AirportAssistantError):
    """Raised when a safety or anti-hallucination policy is violated."""


class MissingRequiredFieldError(ValidationError):
    """
    Raised when a required field is missing from structured input.
    """

    def __init__(
        self,
        field_name: str,
        *,
        stage: str = "unknown",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        message = f"Missing required field: '{field_name}'"
        merged_details = {"field_name": field_name}
        if details:
            merged_details.update(details)
        super().__init__(message, stage=stage, details=merged_details)
        self.field_name = field_name


class InvalidFieldValueError(ValidationError):
    """
    Raised when a field contains an invalid value.
    """

    def __init__(
        self,
        field_name: str,
        field_value: Any,
        *,
        expected: Optional[str] = None,
        stage: str = "unknown",
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        message = f"Invalid value for field '{field_name}': {field_value!r}"
        merged_details = {
            "field_name": field_name,
            "field_value": field_value,
        }
        if expected is not None:
            merged_details["expected"] = expected
        if details:
            merged_details.update(details)
        super().__init__(message, stage=stage, details=merged_details)
        self.field_name = field_name
        self.field_value = field_value
        self.expected = expected