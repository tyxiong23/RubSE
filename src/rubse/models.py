"""Model endpoints and Chat Completions requests sent with requests.post."""

from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path
from typing import Sequence

import requests
from PIL import Image

DEFAULT_MAX_TOKENS = 32768


class FatalRequestError(RuntimeError):
    """A request error that retrying will not fix, such as a wrong key or model ID."""


class RequestRejected(RuntimeError):
    """The endpoint rejected one request, e.g. an image over the model's size limit.

    Retrying will not help, but other samples can still succeed, so only this sample fails.
    """


def _setting(name: str) -> str | None:
    return os.getenv(name, "").strip() or None


def _encode_input_image(path: Path) -> str:
    # As in the experiments, an input image over 4.5 MB (usually a long full-page
    # rendering) is downscaled to 1536 px on its longer side and sent as JPEG.
    if path.stat().st_size > 4.5 * 1024 * 1024:
        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=85)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    with Image.open(path) as image:
        media_type = Image.MIME.get(image.format, "image/png")
    return f"data:{media_type};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _encode_png(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


class Chat:
    """One OpenAI-compatible Chat Completions endpoint."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        max_tokens: int,
        *,
        token_field: str = "max_completion_tokens",
        timeout: int = 600,
        server_hint: str | None = None,
    ):
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self.max_tokens = max_tokens
        self.token_field = token_field
        self.timeout = timeout
        self.server_hint = server_hint

    def post(self, content: list[dict], *, max_tokens: int | None = None) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            self.token_field: max_tokens or self.max_tokens,
        }
        try:
            response = requests.post(self.url, headers=self.headers, json=payload, timeout=self.timeout)
        except requests.ConnectionError as error:
            if self.server_hint:
                raise FatalRequestError(f"Cannot reach {self.url}. {self.server_hint}") from error
            raise
        if response.status_code in (401, 403, 404):
            raise FatalRequestError(f"{self.url} returned {response.status_code}: {response.text[:500]}")
        if response.status_code in (400, 422):
            raise RequestRejected(f"{self.url} returned {response.status_code}: {response.text[:500]}")
        response.raise_for_status()
        message = response.json()["choices"][0]["message"]
        text = (message.get("content") or "").strip()
        if not text:
            raise ValueError("The model returned no answer text.")
        return text

    def generate(self, prompt: str, images: Sequence[Path]) -> str:
        """Executor request: the target screenshot, the previous rendering, then the prompt text."""
        content = [{"type": "image_url", "image_url": {"url": _encode_input_image(p)}} for p in images]
        content.append({"type": "text", "text": prompt})
        return self.post(content)

    def judge(self, prompt: str, reference: Path, rendering: Path, *, max_tokens: int) -> str:
        """Judge request as in the experiments: the prompt text, the reference, then the rendering."""
        content = [
            {"type": "text", "text": "question: " + prompt},
            {"type": "image_url", "image_url": {"url": _encode_png(reference)}},
            {"type": "image_url", "image_url": {"url": _encode_png(rendering)}},
        ]
        return self.post(content, max_tokens=max_tokens)


def with_retries(call, attempts: int, label: str):
    """Retry transient request and parsing errors; never retry a rejected or fatal request."""
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except (FatalRequestError, RequestRejected):
            raise
        except (requests.RequestException, ValueError, KeyError, IndexError) as error:
            if attempt == attempts:
                raise RuntimeError(f"{label}: failed after {attempts} attempts: {error}") from error
            time.sleep(min(60, 10 * attempt))
    raise AssertionError("attempts must be positive")


def _openai_endpoint() -> tuple[str, str]:
    url, key = _setting("OPENAI_BASE_URL"), _setting("OPENAI_API_KEY")
    if not url or not key:
        raise SystemExit("Set OPENAI_API_KEY and OPENAI_BASE_URL in .env.")
    return url, key


def executor(model: str, base_url: str | None = None, max_tokens: int = DEFAULT_MAX_TOKENS) -> Chat:
    """The model being evaluated: OPENAI_BASE_URL, or a local server given by base_url."""
    if base_url:
        # A local vLLM server from scripts/serve_qwen.sh, started without an API key.
        hint = "Start the model server first, e.g. bash scripts/serve_qwen.sh qwen3.5-9b."
        return Chat(model, base_url, "EMPTY", max_tokens, token_field="max_tokens", server_hint=hint)
    return Chat(model, *_openai_endpoint(), max_tokens)


def judge_model(model: str) -> Chat:
    return Chat(model, *_openai_endpoint(), 10000, timeout=180)
