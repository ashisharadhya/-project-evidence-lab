"""Configurable Google GenAI structured-output client with strict schema validation and mock isolation."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional, Protocol, Type, TypeVar

from pydantic import BaseModel, ValidationError

from core.evidence import sanitize_text_for_model
from core.schemas import LLMCallMetrics, LLMConfig

T = TypeVar("T", bound=BaseModel)

_KEY_REDACT_RE = re.compile(r"(?:AIza|AQ\.)[0-9A-Za-z\-_]{10,}")

# Verified Google Developer API Paid-Tier reference prices (USD per 1M tokens) as of Dec 2026.
# Note: Free Tier inference is $0.00; this table provides paid-tier cost reference estimates only.
_PAID_TIER_RATES_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.6-flash": (1.50, 7.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
}


class LLMError(Exception):
    """Base error for model execution failures (never leaks API credentials)."""


class LLMMissingKeyError(LLMError):
    """Raised when GEMINI_API_KEY is not configured for live inference."""


class LLMBudgetExceededError(LLMError):
    """Raised when max_model_calls is reached."""


class LLMTimeoutError(LLMError):
    """Raised when a model request times out after bounded retries."""


class LLMRateLimitError(LLMError):
    """Raised when API rate limits / quotas block inference after bounded retries."""


class LLMSchemaError(LLMError):
    """Raised when model output fails JSON parsing or strict Pydantic validation."""


class LLMContextBudgetError(LLMError):
    """Raised when a caller passes a prompt exceeding input_context_char_budget."""


class StructuredLLMClient(Protocol):
    """Protocol implemented by both live Gemini client and explicit offline mock client."""

    config: LLMConfig
    is_mock: bool
    metrics: list[LLMCallMetrics]

    @property
    def calls_used(self) -> int:
        ...

    def generate_structured(
        self,
        stage: str,
        system_instruction: str,
        user_prompt: str,
        response_model: Type[T],
        thinking_level: Optional[str] = None,
    ) -> tuple[T, LLMCallMetrics]:
        ...


def _redact_secrets(msg: str) -> str:
    sanitized, _ = sanitize_text_for_model(msg, evidence_id="error", file_path="exception")
    return _KEY_REDACT_RE.sub("[REDACTED_API_KEY]", sanitized)


def load_local_env_if_present(env_path: Optional[Path] = None) -> None:
    """Safely populate unset env vars from a local gitignored .env file without printing values."""
    target = env_path or (Path(__file__).resolve().parent.parent / ".env")
    if not target.is_file():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ and val:
            os.environ[key] = val


def resolve_llm_config(overrides: Optional[LLMConfig] = None) -> LLMConfig:
    """Resolve LLMConfig with optional MODEL_ID environment override."""
    load_local_env_if_present()
    cfg = overrides.model_copy() if overrides else LLMConfig()
    env_model = os.environ.get("MODEL_ID", "").strip()
    if env_model and overrides is None:
        cfg.model_id = env_model
    return cfg


def estimate_paid_cost_usd(
    model_id: str,
    input_tokens: Optional[int],
    output_tokens: Optional[int],
    thought_tokens: Optional[int] = None,
) -> Optional[float]:
    """Compute a reference paid-tier USD estimate from token counts."""
    rates = _PAID_TIER_RATES_PER_1M.get(model_id)
    if rates is None or input_tokens is None or output_tokens is None:
        return None
    in_rate, out_rate = rates
    # Output pricing includes thinking tokens in Gemini 3.x/4 docs; avoid double counting if total_output already includes them.
    billable_out = output_tokens
    if thought_tokens and output_tokens < thought_tokens:
        billable_out = output_tokens + thought_tokens
    cost = (input_tokens / 1_000_000.0) * in_rate + (billable_out / 1_000_000.0) * out_rate
    return round(cost, 6)


class GeminiStructuredClient:
    """Google GenAI Interactions API client enforcing strict JSON Schema output and bounded retries."""

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        api_key: Optional[str] = None,
        sdk_client: Optional[Any] = None,
        prior_calls_used: int = 0,
    ) -> None:
        load_local_env_if_present()
        self.config = resolve_llm_config(config)
        self.is_mock = False
        self.metrics: list[LLMCallMetrics] = []
        self._calls_used = max(0, int(prior_calls_used))
        self._instance_tag = uuid.uuid4().hex[:8]

        if sdk_client is not None:
            self._client = sdk_client
        else:
            key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
            if not key:
                raise LLMMissingKeyError(
                    "GEMINI_API_KEY is not set. Export GEMINI_API_KEY in your shell or a gitignored .env file."
                )
            from google import genai

            self._client = genai.Client(api_key=key)

    @property
    def calls_used(self) -> int:
        return self._calls_used

    def _classify_and_wrap_error(self, exc: Exception) -> tuple[LLMError, str, bool]:
        msg = _redact_secrets(str(exc))
        low = msg.lower()
        cls_name = type(exc).__name__.lower()

        if "429" in low or "resource_exhausted" in low or "rate limit" in low or "quota" in low:
            return LLMRateLimitError(f"Gemini API rate limit/quota error: {msg}"), "failed_rate_limit", True
        if "timeout" in low or "timed out" in low or "deadline" in low or "timeout" in cls_name:
            return LLMTimeoutError(f"Gemini API request timed out: {msg}"), "failed_timeout", True
        if any(code in low for code in ("500", "502", "503", "504", "connection", "temporarily unavailable")):
            return LLMError(f"Transient Gemini API error: {msg}"), "failed_error", True
        return LLMError(f"Gemini API request failed ({type(exc).__name__}): {msg}"), "failed_error", False

    def generate_structured(
        self,
        stage: str,
        system_instruction: str,
        user_prompt: str,
        response_model: Type[T],
        thinking_level: Optional[str] = None,
    ) -> tuple[T, LLMCallMetrics]:
        if len(user_prompt) > self.config.input_context_char_budget:
            raise LLMContextBudgetError(
                f"Prompt length ({len(user_prompt)} chars) exceeds input_context_char_budget "
                f"({self.config.input_context_char_budget}). Build prompts via budgeted helper."
            )

        effective_thinking = thinking_level if thinking_level is not None else self.config.thinking_level
        gen_cfg: dict[str, Any] = {"max_output_tokens": self.config.max_output_tokens}
        if effective_thinking:
            gen_cfg["thinking_level"] = effective_thinking

        schema = response_model.model_json_schema()
        last_err: Optional[LLMError] = None

        for attempt in range(1, self.config.max_retries + 2):
            if self._calls_used >= self.config.max_model_calls:
                raise LLMBudgetExceededError(
                    f"Reached max_model_calls budget ({self.config.max_model_calls})."
                )
            self._calls_used += 1
            call_id = f"call_{self._calls_used:03d}_{self._instance_tag}"
            started = time.perf_counter()

            try:
                interaction = self._client.interactions.create(
                    model=self.config.model_id,
                    system_instruction=system_instruction,
                    input=user_prompt,
                    generation_config=gen_cfg,
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": schema,
                    },
                    timeout=self.config.timeout_seconds,
                )
            except Exception as exc:
                latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                wrapped, fail_status, retryable = self._classify_and_wrap_error(exc)
                self.metrics.append(
                    LLMCallMetrics(
                        call_id=call_id,
                        stage=stage,
                        attempt_number=attempt,
                        status=fail_status,  # type: ignore[arg-type]
                        error_detail=str(wrapped),
                        model_id=self.config.model_id,
                        thinking_level=effective_thinking,
                        is_mock=False,
                        latency_ms=latency_ms,
                    )
                )
                last_err = wrapped
                if retryable and attempt <= self.config.max_retries and self._calls_used < self.config.max_model_calls:
                    time.sleep(0.5 * (2 ** (attempt - 1)))
                    continue
                raise wrapped from exc

            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            usage = getattr(interaction, "usage", None)
            in_tok = getattr(usage, "total_input_tokens", None) if usage else None
            out_tok = getattr(usage, "total_output_tokens", None) if usage else None
            thought_tok = getattr(usage, "total_thought_tokens", None) if usage else None
            tot_tok = getattr(usage, "total_tokens", None) if usage else None

            raw_text = getattr(interaction, "output_text", None) or ""
            try:
                parsed = response_model.model_validate_json(raw_text)
            except (ValidationError, json.JSONDecodeError, TypeError) as exc:
                err_msg = _redact_secrets(
                    f"Model output failed strict {response_model.__name__} validation: {exc}"
                )
                self.metrics.append(
                    LLMCallMetrics(
                        call_id=call_id,
                        stage=stage,
                        attempt_number=attempt,
                        status="failed_schema",
                        error_detail=err_msg,
                        model_id=self.config.model_id,
                        thinking_level=effective_thinking,
                        is_mock=False,
                        latency_ms=latency_ms,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        thought_tokens=thought_tok,
                        total_tokens=tot_tok,
                        estimated_paid_usd=estimate_paid_cost_usd(
                            self.config.model_id, in_tok, out_tok, thought_tok
                        ),
                    )
                )
                raise LLMSchemaError(err_msg) from exc

            metric = LLMCallMetrics(
                call_id=call_id,
                stage=stage,
                attempt_number=attempt,
                status="succeeded",
                model_id=self.config.model_id,
                thinking_level=effective_thinking,
                is_mock=False,
                latency_ms=latency_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
                thought_tokens=thought_tok,
                total_tokens=tot_tok,
                estimated_paid_usd=estimate_paid_cost_usd(self.config.model_id, in_tok, out_tok, thought_tok),
            )
            self.metrics.append(metric)
            return parsed, metric

        assert last_err is not None
        raise last_err


class MockStructuredClient:
    """Deterministic offline mock client; always stamps outputs is_mock=True."""

    def __init__(
        self,
        handler: Callable[[str, str, str, Type[BaseModel]], str | dict[str, Any] | Exception],
        config: Optional[LLMConfig] = None,
        prior_calls_used: int = 0,
    ) -> None:
        self.config = config or LLMConfig(model_id="mock-offline-simulator", thinking_level="medium")
        self.is_mock = True
        self._handler = handler
        self.metrics: list[LLMCallMetrics] = []
        self._calls_used = max(0, int(prior_calls_used))
        self._instance_tag = uuid.uuid4().hex[:8]
        self.recorded_prompts: list[dict[str, str]] = []

    @property
    def calls_used(self) -> int:
        return self._calls_used

    def generate_structured(
        self,
        stage: str,
        system_instruction: str,
        user_prompt: str,
        response_model: Type[T],
        thinking_level: Optional[str] = None,
    ) -> tuple[T, LLMCallMetrics]:
        if len(user_prompt) > self.config.input_context_char_budget:
            raise LLMContextBudgetError(
                f"Prompt length ({len(user_prompt)} chars) exceeds input_context_char_budget "
                f"({self.config.input_context_char_budget})."
            )

        effective_thinking = thinking_level if thinking_level is not None else self.config.thinking_level
        self.recorded_prompts.append(
            {"stage": stage, "system_instruction": system_instruction, "user_prompt": user_prompt}
        )

        last_err: Optional[LLMError] = None
        for attempt in range(1, self.config.max_retries + 2):
            if self._calls_used >= self.config.max_model_calls:
                raise LLMBudgetExceededError(
                    f"Reached max_model_calls budget ({self.config.max_model_calls})."
                )
            self._calls_used += 1
            call_id = f"mock_call_{self._calls_used:03d}_{self._instance_tag}"
            started = time.perf_counter()

            result = self._handler(stage, system_instruction, user_prompt, response_model)
            if isinstance(result, Exception):
                latency_ms = round((time.perf_counter() - started) * 1000.0 + 1.0, 2)
                if isinstance(result, LLMTimeoutError):
                    fail_status = "failed_timeout"
                    retryable = True
                elif isinstance(result, LLMRateLimitError):
                    fail_status = "failed_rate_limit"
                    retryable = True
                else:
                    fail_status = "failed_error"
                    retryable = False

                wrapped = result if isinstance(result, LLMError) else LLMError(_redact_secrets(str(result)))
                self.metrics.append(
                    LLMCallMetrics(
                        call_id=call_id,
                        stage=stage,
                        attempt_number=attempt,
                        status=fail_status,  # type: ignore[arg-type]
                        error_detail=_redact_secrets(str(wrapped)),
                        model_id=self.config.model_id,
                        thinking_level=effective_thinking,
                        is_mock=True,
                        latency_ms=latency_ms,
                    )
                )
                if retryable and attempt <= self.config.max_retries and self._calls_used < self.config.max_model_calls:
                    last_err = wrapped
                    continue
                raise wrapped

            raw_json = result if isinstance(result, str) else json.dumps(result)
            latency_ms = round((time.perf_counter() - started) * 1000.0 + 1.0, 2)
            in_tok = max(1, len(user_prompt) // 4)
            out_tok = max(1, len(raw_json) // 4)

            try:
                parsed = response_model.model_validate_json(raw_json)
            except (ValidationError, json.JSONDecodeError, TypeError) as exc:
                err_msg = _redact_secrets(
                    f"Mock output failed strict {response_model.__name__} validation: {exc}"
                )
                self.metrics.append(
                    LLMCallMetrics(
                        call_id=call_id,
                        stage=stage,
                        attempt_number=attempt,
                        status="failed_schema",
                        error_detail=err_msg,
                        model_id=self.config.model_id,
                        thinking_level=effective_thinking,
                        is_mock=True,
                        latency_ms=latency_ms,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        thought_tokens=0,
                        total_tokens=in_tok + out_tok,
                        estimated_paid_usd=0.0,
                    )
                )
                raise LLMSchemaError(err_msg) from exc

            metric = LLMCallMetrics(
                call_id=call_id,
                stage=stage,
                attempt_number=attempt,
                status="succeeded",
                model_id=self.config.model_id,
                thinking_level=effective_thinking,
                is_mock=True,
                latency_ms=latency_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
                thought_tokens=0,
                total_tokens=in_tok + out_tok,
                estimated_paid_usd=0.0,
            )
            self.metrics.append(metric)
            return parsed, metric

        assert last_err is not None
        raise last_err
