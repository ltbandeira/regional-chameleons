"""Single entry point for calling the models listed in config.yaml.

Every provider (OpenRouter, OpenAI and Maritaca) is reached through the OpenAI SDK,
since they share its API format.
"""

import json
import os
from dataclasses import dataclass
from functools import cache
from typing import Any

import openai


@dataclass
class Completion:
    text: str
    model_version: str  # model name reported by the API
    served_by: str | None  # OpenRouter provider that served the request
    usage: dict[str, Any]


class CompletionError(RuntimeError):
    """The API answered without a usable text (refusal, truncation or empty output)."""


@cache
def _client(api_key_env: str, base_url: str | None) -> openai.OpenAI:
    return openai.OpenAI(api_key=os.environ[api_key_env], base_url=base_url)


def complete(
    model: dict[str, Any],
    providers: dict[str, Any],
    user: str,
    system: str | None = None,
    temperature: float | None = None,
    max_tokens: int = 16000,
) -> Completion:
    """Send one stateless request (optional system prompt + one user message)."""
    provider = providers[model["provider"]]
    client = _client(provider["api_key_env"], provider.get("base_url"))

    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": user})
    extra_body = dict(model.get("params", {}))
    if "route" in model:
        extra_body["provider"] = {"order": [model["route"]], "allow_fallbacks": False}
    kwargs = {"model": model["id"], "messages": messages, "extra_body": extra_body}
    # OpenAI's reasoning models reject `max_tokens`.
    kwargs["max_completion_tokens" if model["provider"] == "openai" else "max_tokens"] = max_tokens
    if temperature is not None:
        kwargs["temperature"] = temperature

    response = client.chat.completions.create(**kwargs)
    choice = response.choices[0]
    if choice.finish_reason in ("length", "content_filter"):
        raise CompletionError(f"{model['id']} stopped with finish_reason={choice.finish_reason}")
    text = choice.message.content or ""
    if not text.strip():
        raise CompletionError(f"{model['id']} returned an empty response")
    usage = response.usage.to_dict() if response.usage else {}
    return Completion(text, response.model, getattr(response, "provider", None), usage)


def parse_json(text: str) -> Any:
    """Return the first JSON array or object in a model output."""
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char in "[{":
            try:
                return decoder.raw_decode(text, start)[0]
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON value found in the model output")
