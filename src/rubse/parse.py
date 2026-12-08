"""Extract HTML from model responses and parse the EVOLVE and SELECT outputs."""

from __future__ import annotations

import json
import re

Rubric = dict[str, str]

RUBRIC_TYPES = (
    "layout_geometry",
    "spacing_density",
    "typography_text",
    "styling_visual",
    "completeness",
)

_THINK = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_HTML_BLOCK = re.compile(r"```html\s*([\s\S]*?)\s*```", re.IGNORECASE)


def extract_html(response: str) -> str | None:
    """Return the HTML document outside the <think> block, or None if there is none.

    A response that is itself a whole document is used as is. Otherwise the first
    ```html block is used, as in the experiments' extraction step.
    """
    text = _THINK.sub("", response)
    stripped = text.strip()
    lower = stripped.lower()
    if lower.startswith(("<html", "<!doctype html")) and lower.endswith("</html>"):
        return stripped
    match = _HTML_BLOCK.search(text)
    return match.group(1) if match else None


def _load_json(response: str, opening: str, closing: str):
    text = _THINK.sub("", response).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find(opening), text.rfind(closing)
        if start == -1 or end <= start:
            raise ValueError("No JSON found in the response.") from None
        return json.loads(text[start : end + 1])


def _rubric(item: object) -> Rubric | None:
    if not isinstance(item, dict) or item.get("type") not in RUBRIC_TYPES:
        return None
    if not all(isinstance(item.get(key), str) and item[key].strip() for key in ("title", "description")):
        return None
    return {"title": item["title"].strip(), "description": item["description"].strip(), "type": item["type"]}


def parse_candidates(response: str) -> list[Rubric]:
    """EVOLVE: keep the well-formed rubrics with a valid type, in order."""
    items = _load_json(response, "[", "]")
    if not isinstance(items, list):
        raise ValueError("EVOLVE must return a JSON array.")
    candidates = [rubric for rubric in map(_rubric, items) if rubric]
    if not candidates:
        raise ValueError("EVOLVE returned no valid rubric.")
    return candidates


def parse_selection(response: str, candidates: list[Rubric]) -> Rubric:
    """SELECT: one rubric object; use the matching candidate when the title matches."""
    selected = _rubric(_load_json(response, "{", "}"))
    if selected is None:
        raise ValueError("SELECT must return one rubric object with title, description, and type.")
    for candidate in candidates:
        if candidate["title"] == selected["title"]:
            return candidate
    return selected
