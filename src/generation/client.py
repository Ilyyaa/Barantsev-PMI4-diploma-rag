from __future__ import annotations

from abc import ABC, abstractmethod
import json
from urllib import error, request

from src.generation.config import GenerationConfig
from src.generation.models import GenerationResponse, PromptMessage


class BaseGenerationClient(ABC):
    @abstractmethod
    def generate(self, messages: list[PromptMessage]) -> GenerationResponse:
        raise NotImplementedError


class LocalGenerationClient(BaseGenerationClient):
    def __init__(self, config: GenerationConfig) -> None:
        self._config = config

    def generate(self, messages: list[PromptMessage]) -> GenerationResponse:
        if not messages:
            raise ValueError("messages must not be empty")

        endpoint = self._build_chat_completions_url()
        payload = {
            "model": self._config.model,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in messages
            ],
            "temperature": self._config.temperature,
            "max_tokens": self._config.max_output_tokens,
        }

        raw_response = self._post_json(endpoint, payload)
        return _parse_generation_response(raw_response)

    def _build_chat_completions_url(self) -> str:
        return self._config.base_url.rstrip("/") + "/chat/completions"

    def _post_json(self, url: str, payload: dict[str, object]) -> dict[str, object]:
        data = json.dumps(payload).encode("utf-8")
        http_request = request.Request(
            url=url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with request.urlopen(
                http_request,
                timeout=self._config.timeout_seconds,
            ) as response:
                raw_body = response.read().decode("utf-8")
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"generation HTTP error {exc.code}: {body}"
            ) from exc
        except error.URLError as exc:
            raise RuntimeError(f"generation request failed: {exc.reason}") from exc
        except TimeoutError as exc:
            raise RuntimeError("generation request timed out") from exc

        try:
            decoded = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise RuntimeError("generation response is not valid JSON") from exc

        if not isinstance(decoded, dict):
            raise RuntimeError("generation response must be a JSON object")

        return decoded


def _parse_generation_response(raw_response: dict[str, object]) -> GenerationResponse:
    choices = raw_response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("generation response must contain a non-empty choices list")

    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        raise RuntimeError("generation response choice must be an object")

    message = first_choice.get("message")
    if not isinstance(message, dict):
        raise RuntimeError("generation response choice.message must be an object")

    answer_text = message.get("content")
    if not isinstance(answer_text, str):
        raise RuntimeError("generation response message.content must be a string")

    normalized_answer = answer_text.strip()
    if not normalized_answer:
        raise RuntimeError("generation response content must not be empty")

    return GenerationResponse(
        answer_text=normalized_answer,
    )
