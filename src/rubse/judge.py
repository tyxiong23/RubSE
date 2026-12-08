"""Judge one round's renderings with GPT-5.2 (Appendix A of the paper).

Reads ROUND/output.jsonl and ROUND/images/<id>.png and appends one line per sample to
ROUND/judge.jsonl. Each rendering gets one overall call (0–100) and one call per
aspect (1–7). Judged samples are skipped on a rerun.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

from .data import load_samples, read_jsonl
from .models import Chat, FatalRequestError, judge_model, with_retries

OVERALL_PROMPT = r"""I will provide you with two UI images. The first is the reference UI screenshot; the second is a generated image rendered from VLM-produced code. Evaluate the visual fidelity of the generated image with respect to the reference, scoring from 0 to 100 (0 = not faithful at all, 100 = perfectly faithful).

Consider the following aspects:
- Layout & geometry: structure, alignment, relative positions, and element sizes.
- Spacing: padding, margins, gaps, line-heights, and overall visual density.
- Typography: font sizes/weights, hierarchy, text placement, and line breaks.
- Styling: colors, backgrounds, borders, corner radius, shadows, and button styles.
- Completeness: all visible UI components are present with no omissions or hallucinations.

First provide your reasoning, then output the final score inside LaTeX \boxed{}."""

ASPECT_PROMPT = """You will be shown two UI images. The first is the reference UI screenshot; the second is a generated image rendered from VLM-produced code. Evaluate the visual fidelity of the generated image with respect to the reference, for the following aspect ONLY.

Aspect: {aspect_name}
Definition: {aspect_description}

Scoring: Use a 1–7 Likert scale (1 = not faithful at all, 7 = perfectly faithful).
Score standards (Likert 1–7):
- 7: Perfect match for this aspect; no noticeable differences.
- 6: Very close match; only tiny, hard-to-notice differences.
- 5: Mostly matches; small differences are noticeable but do not change the overall impression.
- 4: Mixed quality; clear differences that moderately affect the aspect.
- 3: Weak match; major differences are obvious and significantly affect the aspect.
- 2: Very poor match; severe differences dominate this aspect.
- 1: Completely unfaithful for this aspect.

Important notes:
- Evaluate only the specified aspect; do NOT consider other aspects.
- Ignore differences in external photographic content that cannot be faithfully reproduced using HTML/CSS.

Output format (strict): Return a single JSON object ONLY, with keys:
- aspect: string, must equal the Aspect name above.
- rationale: justification focusing only on the specified aspect.
- score: integer in [1, 7]."""

ASPECT_DESCRIPTIONS = {
    "layout_geometry": (
        "Layout & geometry: correctness of the overall page structure, including major regions "
        "(e.g., header, sidebar, main content), element alignment, relative positioning, and "
        "approximate element sizes."
    ),
    "spacing_density": (
        "Spacing & density: consistency of padding, margins, gaps, and line-heights, as well as "
        "whether the overall visual density matches the reference UI."
    ),
    "typography_text": (
        "Typography & text hierarchy: faithfulness of font sizes, font weights, hierarchical "
        "relationships between titles and body text, text placement, and line breaks."
    ),
    "styling_visual": (
        "Visual styling: accuracy of colors, backgrounds, borders, corner radius, shadows, dividers, "
        "and button or card styling."
    ),
    "completeness": (
        "Content completeness: whether all visible UI elements in the reference are present in the "
        "generated UI, with no missing components and no hallucinated or extraneous elements."
    ),
}

OVERALL_MAX_TOKENS = 10000
ASPECT_MAX_TOKENS = 4000


def parse_overall(response: str) -> int:
    match = re.search(r"\\boxed\{(\d+)\}", response)
    if not match or not 0 <= int(match.group(1)) <= 100:
        raise ValueError("no score in \\boxed{}")
    return int(match.group(1))


def parse_aspect(response: str) -> int:
    """Read the JSON score; fall back to \\boxed{n} or the last digit 1–7, as in the experiments."""
    text = response.strip()
    match = re.search(r"\{[\s\S]*\}", text)
    for candidate in (text, match.group(0) if match else None):
        try:
            data = json.loads(candidate)
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and "score" in data:
            score = int(data["score"])
            if 1 <= score <= 7:
                return score
            raise ValueError("aspect score outside 1–7")
    match = re.search(r"\\boxed\s*\{\s*([1-7])\s*\}", text)
    if match:
        return int(match.group(1))
    digits = re.findall(r"(?<!\d)([1-7])(?!\d)", text)
    if digits:
        return int(digits[-1])
    raise ValueError("no aspect score")


def judge_sample(client: Chat, reference: Path, rendering: Path, attempts: int, label: str) -> dict:
    def ask(prompt: str, parse, max_tokens: int, name: str):
        def call():
            response = client.judge(prompt, reference, rendering, max_tokens=max_tokens)
            return parse(response), response
        return with_retries(call, attempts, f"{label} {name}")

    overall, overall_text = ask(OVERALL_PROMPT, parse_overall, OVERALL_MAX_TOKENS, "overall")
    aspects, texts = {}, {"overall": overall_text}
    for aspect, description in ASPECT_DESCRIPTIONS.items():
        prompt = ASPECT_PROMPT.format(aspect_name=aspect, aspect_description=description)
        aspects[aspect], texts[aspect] = ask(prompt, parse_aspect, ASPECT_MAX_TOKENS, aspect)
    return {"overall": overall, "aspects": aspects, "responses": texts}


def sample_scores(record: dict) -> tuple[float, float]:
    """A sample's overall score and the mean of its five aspect scores."""
    return record["overall"], mean(record["aspects"].values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="ROUND/output.jsonl")
    parser.add_argument("--model", required=True, help="Judge model ID, e.g. gpt-5.2.")
    parser.add_argument("--data", type=Path, required=True, help="Benchmark folder with the reference screenshots.")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--attempts", type=int, default=3, help="Tries per judge call.")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args()
    load_dotenv(args.env_file)

    if not args.input.is_file():
        raise SystemExit(f"No model outputs in {args.input}.")
    round_dir = args.input.parent
    out_file = round_dir / "judge.jsonl"
    references = {sample.id: sample.image for sample in load_samples(args.data)}
    done = {record["id"] for record in read_jsonl(out_file)}
    todo = []
    for record in read_jsonl(args.input):
        rendering = round_dir / "images" / f"{record['id']}.png"
        if record["id"] in done:
            continue
        if not rendering.is_file():
            print(f"Skipping {record['id']}: no rendering", flush=True)
            continue
        todo.append((record["id"], references[record["id"]], rendering))

    print(f"Judging {len(todo)} renderings in {round_dir} ({len(done)} done)", flush=True)
    failed = []
    if todo:
        client = judge_model(args.model)
        lock = threading.Lock()

        def work(item) -> None:
            sample_id, reference, rendering = item
            try:
                scores = judge_sample(client, reference, rendering, args.attempts, sample_id)
            except FatalRequestError:
                raise
            except Exception as error:  # Keep going; rerunning retries this sample.
                print(f"Failed {sample_id}: {error}", flush=True)
                with lock:
                    failed.append(sample_id)
                return
            line = {"id": sample_id, "judge": client.model, **scores}
            with lock, out_file.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(line, ensure_ascii=False) + "\n")

        pool = ThreadPoolExecutor(max_workers=max(1, args.workers))
        try:
            for future in as_completed([pool.submit(work, item) for item in todo]):
                future.result()
        except FatalRequestError as error:
            pool.shutdown(wait=False, cancel_futures=True)
            raise SystemExit(f"RubSE: {error}") from None
        pool.shutdown()

    scores = [sample_scores(record) for record in read_jsonl(out_file)]
    if scores:
        print(
            f"{round_dir}: overall {mean(s[0] for s in scores):.2f}, "
            f"aspect {mean(s[1] for s in scores):.4f}, {len(scores)} samples",
            flush=True,
        )
    if failed:
        print(f"{len(failed)} renderings were not judged. Rerun the same command to retry them.", flush=True)
        if len(failed) == len(todo):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
