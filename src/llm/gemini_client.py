"""Gemini API client with structured responses, caching, and retries."""

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Callable, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from src.llm.request_budget import (
    RequestBudget,
    RequestBudgetAborted,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / ".cache" / "gemini"

load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

T = TypeVar("T", bound=BaseModel)

RETRYABLE_STATUS_CODES = {500, 502, 503, 504}


class GeminiClientError(RuntimeError):
    """Raised when Gemini cannot produce a valid response."""


class GeminiClient:
    """Gemini client with optional shared request budgeting."""

    def __init__(
        self,
        model: str | None = None,
        use_cache: bool = True,
        max_attempts: int = 2,
        retry_delay: float = 1.0,
        diagnostic_callback: Callable[[dict], None] | None = None,
        request_budget: RequestBudget | None = None,
        request_callback: Callable[[dict], None] | None = None,
    ):
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise GeminiClientError(
                "GEMINI_API_KEY is missing. Configure it in .env."
            )

        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")

        if retry_delay < 0:
            raise ValueError("retry_delay cannot be negative.")

        self.model = model or os.getenv(
            "GEMINI_MODEL", "gemini-3.5-flash-lite"
        )
        self.use_cache = use_cache
        self.max_attempts = max_attempts
        self.retry_delay = retry_delay
        self.diagnostic_callback = diagnostic_callback
        self.request_budget = request_budget
        self.request_callback = request_callback

        self.client = genai.Client(api_key=api_key)

    def _cache_path(
        self,
        prompt: str,
        response_schema: type[BaseModel],
    ) -> Path:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "schema": response_schema.model_json_schema(),
            "temperature": 0,
        }

        encoded = json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")

        cache_key = hashlib.sha256(encoded).hexdigest()
        return CACHE_DIR / f"{cache_key}.json"

    def _read_cache(
        self,
        cache_path: Path,
        response_schema: type[T],
    ) -> T | None:
        if not cache_path.is_file():
            return None

        try:
            return response_schema.model_validate_json(
                cache_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return None

    def _write_cache(
        self,
        cache_path: Path,
        result: BaseModel,
    ) -> None:
        temporary_path = None

        try:
            cache_path.parent.mkdir(
                parents=True,
                exist_ok=True,
                mode=0o700,
            )

            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=cache_path.parent,
                prefix=".tmp_",
                suffix=".json",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                os.chmod(temporary_path, 0o600)
                temporary_file.write(result.model_dump_json())

            os.replace(temporary_path, cache_path)

        except OSError:
            pass

        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def _emit_diagnostic(self, event: dict) -> None:
        """Emit failure metadata without affecting inference."""
        if self.diagnostic_callback is None:
            return

        try:
            self.diagnostic_callback(event)
        except Exception:
            pass

    def _emit_request_event(self, event: dict) -> None:
        """Emit sanitized request lifecycle metadata."""
        if self.request_callback is None:
            return

        try:
            self.request_callback(event)
        except Exception:
            pass

    def _request_with_retries(
        self,
        prompt: str,
        response_schema: type[T],
    ) -> T:
        for attempt in range(1, self.max_attempts + 1):
            try:
                if self.request_budget is not None:
                    self.request_budget.acquire()

                self._emit_request_event({
                    "event": "gemini_request_started",
                    "attempt": attempt,
                    "model": self.model,
                })

                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_json_schema=(
                            response_schema.model_json_schema()
                        ),
                        temperature=0,
                    ),
                )

                self._emit_request_event({
                    "event": "gemini_api_success",
                    "attempt": attempt,
                    "model": self.model,
                })

                if not response.text:
                    raise GeminiClientError(
                        "Gemini returned an empty response."
                    )

                try:
                    return response_schema.model_validate_json(
                        response.text
                    )
                except ValidationError as exc:
                    raise GeminiClientError(
                        "Gemini returned invalid structured JSON."
                    ) from exc

            except RequestBudgetAborted as exc:
                raise GeminiClientError(
                    "Gemini request budget aborted; no API call made."
                ) from exc

            except errors.APIError as exc:
                status_code = exc.code

                if status_code == 429:
                    category = "rate_limited"
                elif status_code in (400, 422):
                    category = "invalid_request"
                elif status_code in (401, 403):
                    category = "authentication_or_permission"
                elif status_code == 404:
                    category = "model_or_resource_not_found"
                elif status_code in RETRYABLE_STATUS_CODES:
                    category = "server_error"
                else:
                    category = "other_api_error"

                self._emit_diagnostic({
                    "event": "gemini_api_failure",
                    "http_status": status_code,
                    "error_category": category,
                    "attempt": attempt,
                    "model": self.model,
                })

                if (
                    status_code == 429
                    and self.request_budget is not None
                ):
                    self.request_budget.abort()

                can_retry = (
                    status_code in RETRYABLE_STATUS_CODES
                    and attempt < self.max_attempts
                )

                if not can_retry:
                    raise GeminiClientError(
                        f"Gemini API request failed "
                        f"(HTTP {status_code})."
                    ) from exc

                delay = self.retry_delay * (2 ** (attempt - 1))

                print(
                    f"Gemini temporary error ({status_code}). "
                    f"Retrying application request "
                    f"{attempt + 1}/{self.max_attempts}."
                )

                time.sleep(delay)

            except GeminiClientError:
                raise

            except Exception as exc:
                raise GeminiClientError(
                    f"Gemini request failed "
                    f"({type(exc).__name__})."
                ) from exc

        raise GeminiClientError(
            "Gemini request attempts exhausted."
        )

    def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
    ) -> T:
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        cache_path = self._cache_path(prompt, response_schema)

        if self.use_cache:
            cached = self._read_cache(cache_path, response_schema)

            if cached is not None:
                print("Gemini cache: HIT")
                return cached

            print("Gemini cache: MISS")

        result = self._request_with_retries(
            prompt,
            response_schema,
        )

        if self.use_cache:
            self._write_cache(cache_path, result)

        return result

    def close(self) -> None:
        self.client.close()
