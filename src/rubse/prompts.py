"""Text instructions for direct generation and the Appendix D repair stages."""

import json
from pathlib import Path

from .parse import Rubric

Prompt = tuple[str, list[Path]]

# The direct baseline uses the experiment's design2code-v1 prompt.
DIRECT = """You are an expert web developer who specializes in HTML and CSS.
A user will provide you with a screenshot of a webpage.
You need to return a single html file that uses HTML and CSS to reproduce the given website.
Include all CSS code in the HTML file itself.
Do not hallucinate any dependencies to external files. You do not need to include JavaScript scripts for dynamic interactions.
Pay attention to things like size, text, position, and color of all the elements, as well as the overall layout.
Respond with the content of the HTML+CSS file:"""

_REVISION_FORMAT = """2. Then, output exactly one ```html``` code block.
   - The code block must contain a single complete HTML document.
   - Include all CSS inside <style> tags.
   - Do not use JavaScript.
   - Do not reference any external files, libraries, images, or fonts.
   - Use a fixed 1920×1080 viewport/aspect ratio. Set the root layout to exactly 1920px wide and 1080px tall, and avoid responsive rules that change this aspect ratio.

Critical: Do not output anything other than the <think> block followed immediately by the ```html``` block. No extra text before, between, or after them."""

NAIVE = """You are an expert web developer specializing in HTML and CSS.
The user will provide:
- A target webpage screenshot (ground-truth UI).
- A screenshot/render of a previous HTML+CSS attempt.
- The previous attempt’s HTML+CSS source.

Your task is to improve the previous HTML+CSS so that the rendered page matches the target screenshot more closely.

Output format requirements:
1. First, output a <think>...</think> block.
   - Compare the previous attempt against the target screenshot.
   - Identify mismatches and what to change: layout, spacing, typography, colors, alignment, and missing elements.
   - This is internal analysis; do not include any code here.

""" + _REVISION_FORMAT + """

The first image is the target screenshot, the second image is the previous rendered UI. The HTML text is the previous attempt to improve."""

EVOLVE = """You are an expert UI evaluator and web developer.
The user will provide:
- A target webpage screenshot (ground-truth UI).
- A screenshot/render of a previous HTML+CSS attempt.
- The previous attempt’s HTML+CSS source.
- Optionally, a JSON array of previously-addressed rubrics from earlier rounds; these are history items to avoid.

Your task is to produce a list of actionable, example-specific rubrics that identify the most important ways the HTML/CSS should be improved so its rendered page matches the target screenshot more closely.

If rubric history is provided, generate only new rubrics for remaining mismatches and do not restate, rephrase, or slightly vary historical rubrics.

Each rubric must be assigned one type from this fixed set:
- layout_geometry: page structure, major regions, alignment, relative positioning, and element sizes.
- spacing_density: padding, margins, gaps, line-heights, and overall visual density.
- typography_text: font sizes, font weights, text hierarchy, text placement, and line breaks.
- styling_visual: colors, backgrounds, borders, corner radius, shadows, dividers, and button or card styling.
- completeness: missing visible UI elements, hallucinated components, and extraneous elements.

Rubric design requirements:
- Each rubric must be concrete, checkable, and specific to this example.
- Clearly describe what is currently mismatched and how it should be corrected.
- Ground every rubric in observable evidence from the provided images and HTML.
- Avoid generic or reusable UI advice.
- Produce 3–8 rubrics, ordered roughly by importance.

Output only a single JSON array. Each element must be a JSON object with exactly three keys: title, description, and type. Do not include commentary, markdown, code blocks, or text outside the JSON array."""

SELECT = """You are an expert UI evaluator and web developer.
The user will provide:
- A target webpage screenshot (ground-truth UI).
- A screenshot/render of a previous HTML+CSS attempt.
- The previous attempt’s HTML+CSS source.
- A JSON array of candidate rubrics, each with title, description, and type.

Your task is to select the single most critical rubric from the candidate list: the one that, if addressed, would produce the greatest improvement in visual similarity between the rendered page and the target screenshot.

Selection criteria:
- Prioritize issues that are visually prominent and immediately apparent.
- Prefer rubrics where fixing the issue requires a targeted, well-scoped HTML/CSS change.
- Consider visual impact relative to implementation effort.
- Do not select a rubric that is already well-resolved in the previous attempt.

Output only a single JSON object with exactly three keys: title, description, and type. The object must be copied exactly from the candidate list. Do not include commentary, markdown, code blocks, or text outside the JSON object."""

IMPROVE = """You are an expert web developer specializing in HTML and CSS.
The user will provide:
- A target webpage screenshot (ground-truth UI).
- A screenshot/render of a previous HTML+CSS attempt.
- The previous attempt’s HTML+CSS source.
- A JSON object containing the selected improvement rubric.

Your task is to improve the previous HTML+CSS so that the rendered page matches the target screenshot more closely.

Output format requirements:
1. First, output a <think>...</think> block.
   - Use the provided rubric as a checklist.
   - Compare the previous attempt against the target screenshot.
   - Identify the top mismatches and propose concrete HTML/CSS changes.
   - This is internal analysis; do not include any code here.

""" + _REVISION_FORMAT


def direct_prompt(target: Path) -> Prompt:
    return DIRECT, [target]


def naive_prompt(target: Path, previous_render: Path, html: str) -> Prompt:
    return _revision_input(NAIVE, target, previous_render, html)


def evolve_prompt(
    target: Path, previous_render: Path, html: str, history: list[Rubric]
) -> Prompt:
    prompt, images = _revision_input(EVOLVE, target, previous_render, html)
    if history:
        prompt += _json_input("Previously addressed rubrics to avoid", history)
    return prompt, images


def select_prompt(
    target: Path, previous_render: Path, html: str, candidates: list[Rubric]
) -> Prompt:
    prompt, images = _revision_input(SELECT, target, previous_render, html)
    return prompt + _json_input("Candidate rubrics", candidates), images


def improve_prompt(
    target: Path, previous_render: Path, html: str, rubric: Rubric
) -> Prompt:
    prompt, images = _revision_input(IMPROVE, target, previous_render, html)
    return prompt + _json_input("Selected rubric", rubric), images


def _revision_input(instructions: str, target: Path, previous_render: Path, html: str) -> Prompt:
    return f"{instructions}\n\nPrevious HTML+CSS\n\n```html\n{html}\n```", [target, previous_render]


def _json_input(label: str, value: Rubric | list[Rubric]) -> str:
    payload = json.dumps(value, ensure_ascii=False, indent=2)
    return f"\n\n{label}\n\n```json\n{payload}\n```"
