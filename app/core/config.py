from __future__ import annotations

from dotenv import load_dotenv
load_dotenv()

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from app.core.constants import (
    DEFAULT_USER_LANGUAGE,
    HIGH_AMBIGUITY_THRESHOLD,
    HIGH_COMPLETENESS_THRESHOLD,
    HIGH_INTENT_CONFIDENCE,
    MAX_MULTI_QUERY_EXPANSIONS,
    MAX_QUERY_LENGTH,
    MAX_REWRITTEN_QUERY_VARIANTS,
    MAX_SESSION_HISTORY_MESSAGES,
    MIN_INTENT_CONFIDENCE,
    MIN_QUERY_LENGTH,
    PROJECT_NAME,
    PROJECT_STAGE,
    PROJECT_VERSION,
    STRATEGY_CLARIFICATION,
    SUPPORTED_INTERFACE_LANGUAGES,
)
from app.core.exceptions import ConfigurationError, EnvironmentVariableError


TRUE_VALUES: Final[set[str]] = {"1", "true", "yes", "on", "y"}
FALSE_VALUES: Final[set[str]] = {"0", "false", "no", "off", "n"}


def _read_str(
    name: str,
    *,
    default: str | None = None,
    required: bool = False,
    strip: bool = True,
) -> str:
    value = os.getenv(name, default)

    if value is None:
        if required:
            raise EnvironmentVariableError(
                f"Required environment variable '{name}' is missing.",
                stage="config_loading",
                details={"env_var": name},
            )
        return ""

    if strip:
        value = value.strip()

    if required and not value:
        raise EnvironmentVariableError(
            f"Environment variable '{name}' is empty.",
            stage="config_loading",
            details={"env_var": name},
        )

    return value


def _read_int(
    name: str,
    *,
    default: int,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    raw_value = os.getenv(name)
    value = default if raw_value is None else raw_value.strip()

    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise EnvironmentVariableError(
            f"Environment variable '{name}' must be an integer.",
            stage="config_loading",
            details={"env_var": name, "value": raw_value},
        ) from exc

    if minimum is not None and parsed < minimum:
        raise EnvironmentVariableError(
            f"Environment variable '{name}' must be >= {minimum}.",
            stage="config_loading",
            details={"env_var": name, "value": parsed, "minimum": minimum},
        )

    if maximum is not None and parsed > maximum:
        raise EnvironmentVariableError(
            f"Environment variable '{name}' must be <= {maximum}.",
            stage="config_loading",
            details={"env_var": name, "value": parsed, "maximum": maximum},
        )

    return parsed


def _read_float(
    name: str,
    *,
    default: float,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    raw_value = os.getenv(name)
    value = default if raw_value is None else raw_value.strip()

    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise EnvironmentVariableError(
            f"Environment variable '{name}' must be a float.",
            stage="config_loading",
            details={"env_var": name, "value": raw_value},
        ) from exc

    if minimum is not None and parsed < minimum:
        raise EnvironmentVariableError(
            f"Environment variable '{name}' must be >= {minimum}.",
            stage="config_loading",
            details={"env_var": name, "value": parsed, "minimum": minimum},
        )

    if maximum is not None and parsed > maximum:
        raise EnvironmentVariableError(
            f"Environment variable '{name}' must be <= {maximum}.",
            stage="config_loading",
            details={"env_var": name, "value": parsed, "maximum": maximum},
        )

    return parsed


def _read_bool(name: str, *, default: bool) -> bool:
    raw_value = os.getenv(name)

    if raw_value is None:
        return default

    normalized = raw_value.strip().lower()

    if normalized in TRUE_VALUES:
        return True

    if normalized in FALSE_VALUES:
        return False

    raise EnvironmentVariableError(
        f"Environment variable '{name}' must be a boolean.",
        stage="config_loading",
        details={"env_var": name, "value": raw_value},
    )


def _ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


@dataclass(slots=True, frozen=True)
class AppMetadata:
    project_name: str = PROJECT_NAME
    project_version: str = PROJECT_VERSION
    project_stage: str = PROJECT_STAGE


@dataclass(slots=True, frozen=True)
class PathSettings:
    base_dir: Path
    data_dir: Path
    logs_dir: Path
    cache_dir: Path
    prompts_dir: Path

    @classmethod
    def from_env(cls) -> "PathSettings":
        base_dir = Path(_read_str("APP_BASE_DIR", default=str(Path.cwd()))).resolve()

        data_dir = _ensure_directory(
            Path(_read_str("APP_DATA_DIR", default=str(base_dir / "data")))
        )
        logs_dir = _ensure_directory(
            Path(_read_str("APP_LOGS_DIR", default=str(base_dir / "logs")))
        )
        cache_dir = _ensure_directory(
            Path(_read_str("APP_CACHE_DIR", default=str(base_dir / ".cache")))
        )
        prompts_dir = _ensure_directory(
            Path(_read_str("APP_PROMPTS_DIR", default=str(base_dir / "prompts")))
        )

        return cls(
            base_dir=base_dir,
            data_dir=data_dir,
            logs_dir=logs_dir,
            cache_dir=cache_dir,
            prompts_dir=prompts_dir,
        )


@dataclass(slots=True, frozen=True)
class RuntimeSettings:
    environment: str
    debug: bool
    log_level: str
    timezone: str

    @classmethod
    def from_env(cls) -> "RuntimeSettings":
        return cls(
            environment=_read_str("APP_ENV", default="development"),
            debug=_read_bool("APP_DEBUG", default=True),
            log_level=_read_str("APP_LOG_LEVEL", default="INFO").upper(),
            timezone=_read_str("APP_TIMEZONE", default="Africa/Algiers"),
        )


@dataclass(slots=True, frozen=True)
class LanguageSettings:
    default_user_language: str
    supported_interface_languages: tuple[str, ...]

    @classmethod
    def from_env(cls) -> "LanguageSettings":
        default_language = _read_str(
            "APP_DEFAULT_LANGUAGE",
            default=DEFAULT_USER_LANGUAGE,
        )

        if default_language not in SUPPORTED_INTERFACE_LANGUAGES:
            raise ConfigurationError(
                "Default language is not supported.",
                stage="config_validation",
                details={
                    "default_language": default_language,
                    "supported_languages": SUPPORTED_INTERFACE_LANGUAGES,
                },
            )

        return cls(
            default_user_language=default_language,
            supported_interface_languages=SUPPORTED_INTERFACE_LANGUAGES,
        )


@dataclass(slots=True, frozen=True)
class ValidationSettings:
    min_query_length: int
    max_query_length: int
    max_session_history_messages: int

    @classmethod
    def from_env(cls) -> "ValidationSettings":
        min_query_length = _read_int(
            "APP_MIN_QUERY_LENGTH",
            default=MIN_QUERY_LENGTH,
            minimum=1,
        )
        max_query_length = _read_int(
            "APP_MAX_QUERY_LENGTH",
            default=MAX_QUERY_LENGTH,
            minimum=10,
        )
        max_session_history_messages = _read_int(
            "APP_MAX_SESSION_HISTORY_MESSAGES",
            default=MAX_SESSION_HISTORY_MESSAGES,
            minimum=0,
            maximum=100,
        )

        if min_query_length > max_query_length:
            raise ConfigurationError(
                "Minimum query length cannot be greater than maximum query length.",
                stage="config_validation",
                details={
                    "min_query_length": min_query_length,
                    "max_query_length": max_query_length,
                },
            )

        return cls(
            min_query_length=min_query_length,
            max_query_length=max_query_length,
            max_session_history_messages=max_session_history_messages,
        )


@dataclass(slots=True, frozen=True)
class ThresholdSettings:
    min_intent_confidence: float
    high_intent_confidence: float
    high_ambiguity_threshold: float
    high_completeness_threshold: float

    @classmethod
    def from_env(cls) -> "ThresholdSettings":
        min_intent_confidence = _read_float(
            "APP_MIN_INTENT_CONFIDENCE",
            default=MIN_INTENT_CONFIDENCE,
            minimum=0.0,
            maximum=1.0,
        )
        high_intent_confidence = _read_float(
            "APP_HIGH_INTENT_CONFIDENCE",
            default=HIGH_INTENT_CONFIDENCE,
            minimum=0.0,
            maximum=1.0,
        )
        high_ambiguity_threshold = _read_float(
            "APP_HIGH_AMBIGUITY_THRESHOLD",
            default=HIGH_AMBIGUITY_THRESHOLD,
            minimum=0.0,
            maximum=1.0,
        )
        high_completeness_threshold = _read_float(
            "APP_HIGH_COMPLETENESS_THRESHOLD",
            default=HIGH_COMPLETENESS_THRESHOLD,
            minimum=0.0,
            maximum=1.0,
        )

        if min_intent_confidence > high_intent_confidence:
            raise ConfigurationError(
                "Minimum intent confidence cannot exceed high intent confidence.",
                stage="config_validation",
                details={
                    "min_intent_confidence": min_intent_confidence,
                    "high_intent_confidence": high_intent_confidence,
                },
            )

        return cls(
            min_intent_confidence=min_intent_confidence,
            high_intent_confidence=high_intent_confidence,
            high_ambiguity_threshold=high_ambiguity_threshold,
            high_completeness_threshold=high_completeness_threshold,
        )


@dataclass(slots=True, frozen=True)
class RewritingSettings:
    enable_contextual_rewriting: bool
    max_rewritten_query_variants: int
    max_multi_query_expansions: int

    @classmethod
    def from_env(cls) -> "RewritingSettings":
        return cls(
            enable_contextual_rewriting=_read_bool(
                "APP_ENABLE_CONTEXTUAL_REWRITING",
                default=True,
            ),
            max_rewritten_query_variants=_read_int(
                "APP_MAX_REWRITTEN_QUERY_VARIANTS",
                default=MAX_REWRITTEN_QUERY_VARIANTS,
                minimum=1,
                maximum=20,
            ),
            max_multi_query_expansions=_read_int(
                "APP_MAX_MULTI_QUERY_EXPANSIONS",
                default=MAX_MULTI_QUERY_EXPANSIONS,
                minimum=1,
                maximum=20,
            ),
        )


@dataclass(slots=True, frozen=True)
class StrategySettings:
    default_strategy_on_low_confidence: str
    enable_query2doc: bool
    enable_hyde: bool
    enable_rag_fusion: bool

    @classmethod
    def from_env(cls) -> "StrategySettings":
        default_strategy = _read_str(
            "APP_DEFAULT_STRATEGY_ON_LOW_CONFIDENCE",
            default=STRATEGY_CLARIFICATION,
        )

        return cls(
            default_strategy_on_low_confidence=default_strategy,
            enable_query2doc=_read_bool("APP_ENABLE_QUERY2DOC", default=True),
            enable_hyde=_read_bool("APP_ENABLE_HYDE", default=True),
            enable_rag_fusion=_read_bool("APP_ENABLE_RAG_FUSION", default=True),
        )


@dataclass(slots=True, frozen=True)
class ModelSettings:
    primary_llm_model: str
    fallback_llm_model: str
    embedding_model: str

    @classmethod
    def from_env(cls) -> "ModelSettings":
        return cls(
            primary_llm_model=_read_str(
                "APP_PRIMARY_LLM_MODEL",
                default="qwen2.5:14b",
            ),
            fallback_llm_model=_read_str(
                "APP_FALLBACK_LLM_MODEL",
                default="mistral:7b-instruct",
            ),
            embedding_model=_read_str(
                "APP_EMBEDDING_MODEL",
                default="bge-m3",
            ),
        )


@dataclass(slots=True, frozen=True)
class MonitoringSettings:
    enable_structured_logging: bool
    enable_timing_metrics: bool
    enable_debug_payload_logging: bool

    @classmethod
    def from_env(cls) -> "MonitoringSettings":
        return cls(
            enable_structured_logging=_read_bool(
                "APP_ENABLE_STRUCTURED_LOGGING",
                default=True,
            ),
            enable_timing_metrics=_read_bool(
                "APP_ENABLE_TIMING_METRICS",
                default=True,
            ),
            enable_debug_payload_logging=_read_bool(
                "APP_ENABLE_DEBUG_PAYLOAD_LOGGING",
                default=False,
            ),
        )


@dataclass(slots=True, frozen=True)
class Settings:
    metadata: AppMetadata = field(default_factory=AppMetadata)
    paths: PathSettings = field(default_factory=PathSettings.from_env)
    runtime: RuntimeSettings = field(default_factory=RuntimeSettings.from_env)
    language: LanguageSettings = field(default_factory=LanguageSettings.from_env)
    validation: ValidationSettings = field(default_factory=ValidationSettings.from_env)
    thresholds: ThresholdSettings = field(default_factory=ThresholdSettings.from_env)
    rewriting: RewritingSettings = field(default_factory=RewritingSettings.from_env)
    strategy: StrategySettings = field(default_factory=StrategySettings.from_env)
    models: ModelSettings = field(default_factory=ModelSettings.from_env)
    monitoring: MonitoringSettings = field(default_factory=MonitoringSettings.from_env)

    def validate(self) -> None:
        if self.language.default_user_language not in self.language.supported_interface_languages:
            raise ConfigurationError(
                "Configured default user language is invalid.",
                stage="settings_validation",
                details={
                    "default_user_language": self.language.default_user_language,
                    "supported_interface_languages": self.language.supported_interface_languages,
                },
            )

        if self.validation.min_query_length <= 0:
            raise ConfigurationError(
                "Minimum query length must be greater than zero.",
                stage="settings_validation",
                details={"min_query_length": self.validation.min_query_length},
            )

        if self.validation.max_query_length < self.validation.min_query_length:
            raise ConfigurationError(
                "Maximum query length must be greater than or equal to minimum query length.",
                stage="settings_validation",
                details={
                    "min_query_length": self.validation.min_query_length,
                    "max_query_length": self.validation.max_query_length,
                },
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "metadata": {
                "project_name": self.metadata.project_name,
                "project_version": self.metadata.project_version,
                "project_stage": self.metadata.project_stage,
            },
            "paths": {
                "base_dir": str(self.paths.base_dir),
                "data_dir": str(self.paths.data_dir),
                "logs_dir": str(self.paths.logs_dir),
                "cache_dir": str(self.paths.cache_dir),
                "prompts_dir": str(self.paths.prompts_dir),
            },
            "runtime": {
                "environment": self.runtime.environment,
                "debug": self.runtime.debug,
                "log_level": self.runtime.log_level,
                "timezone": self.runtime.timezone,
            },
            "language": {
                "default_user_language": self.language.default_user_language,
                "supported_interface_languages": self.language.supported_interface_languages,
            },
            "validation": {
                "min_query_length": self.validation.min_query_length,
                "max_query_length": self.validation.max_query_length,
                "max_session_history_messages": self.validation.max_session_history_messages,
            },
            "thresholds": {
                "min_intent_confidence": self.thresholds.min_intent_confidence,
                "high_intent_confidence": self.thresholds.high_intent_confidence,
                "high_ambiguity_threshold": self.thresholds.high_ambiguity_threshold,
                "high_completeness_threshold": self.thresholds.high_completeness_threshold,
            },
            "rewriting": {
                "enable_contextual_rewriting": self.rewriting.enable_contextual_rewriting,
                "max_rewritten_query_variants": self.rewriting.max_rewritten_query_variants,
                "max_multi_query_expansions": self.rewriting.max_multi_query_expansions,
            },
            "strategy": {
                "default_strategy_on_low_confidence": self.strategy.default_strategy_on_low_confidence,
                "enable_query2doc": self.strategy.enable_query2doc,
                "enable_hyde": self.strategy.enable_hyde,
                "enable_rag_fusion": self.strategy.enable_rag_fusion,
            },
            "models": {
                "primary_llm_model": self.models.primary_llm_model,
                "fallback_llm_model": self.models.fallback_llm_model,
                "embedding_model": self.models.embedding_model,
            },
            "monitoring": {
                "enable_structured_logging": self.monitoring.enable_structured_logging,
                "enable_timing_metrics": self.monitoring.enable_timing_metrics,
                "enable_debug_payload_logging": self.monitoring.enable_debug_payload_logging,
            },
        }


def load_settings() -> Settings:
    settings = Settings()
    settings.validate()
    return settings


settings = load_settings()