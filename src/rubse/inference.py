"""Generate one round of Direct, naïve self-evolution, or RubSE outputs.

Direct writes round 0 from the target screenshot alone. A refinement round reads the
previous round's HTML and rendering from --prev, and RubSE also reads its rubric history.
Each line of OUTPUT/output.jsonl holds one sample's raw response. RubSE lines also hold
the candidate rubrics, the selected rubric, and the history after this round.
Run scripts/eval.sh on OUTPUT afterwards to render the HTML and judge the renderings.
"""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

from . import prompts
from .data import DatasetSample, load_samples, read_jsonl
from .models import DEFAULT_MAX_TOKENS, Chat, FatalRequestError, executor, with_retries
from .parse import Rubric, extract_html, parse_candidates, parse_selection


def _html_response(client: Chat, inputs: prompts.Prompt, attempts: int, label: str) -> str:
    def call() -> str:
        response = client.generate(*inputs)
        if extract_html(response) is None:
            raise ValueError("no HTML document in the response")
        return response

    return with_retries(call, attempts, label)


def run_sample(
    sample: DatasetSample,
    method: str,
    client: Chat,
    prev: Path | None,
    history: list[Rubric],
    attempts: int,
) -> dict:
    record: dict = {"id": sample.id, "model": client.model}
    if method == "direct":
        record["response"] = _html_response(client, prompts.direct_prompt(sample.image), attempts, sample.id)
        return record

    html = (prev / "html" / f"{sample.id}.html").read_text(encoding="utf-8")
    rendering = prev / "images" / f"{sample.id}.png"
    if method == "naive":
        inputs = prompts.naive_prompt(sample.image, rendering, html)
        record["response"] = _html_response(client, inputs, attempts, sample.id)
        return record

    # RubSE: EVOLVE -> SELECT -> IMPROVE, then append the selected rubric to the history.
    candidates = with_retries(
        lambda: parse_candidates(client.generate(*prompts.evolve_prompt(sample.image, rendering, html, history))),
        attempts, f"{sample.id} EVOLVE",
    )
    selected = with_retries(
        lambda: parse_selection(
            client.generate(*prompts.select_prompt(sample.image, rendering, html, candidates)), candidates
        ),
        attempts, f"{sample.id} SELECT",
    )
    inputs = prompts.improve_prompt(sample.image, rendering, html, selected)
    record["candidates"] = candidates
    record["rubric"] = selected
    record["response"] = _html_response(client, inputs, attempts, f"{sample.id} IMPROVE")
    record["history"] = [*history, selected]
    return record


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=("direct", "naive", "rubse"), required=True)
    parser.add_argument("--model", required=True, help="Model ID sent to the endpoint, e.g. gpt-5.4.")
    parser.add_argument("--base-url", help="Local server without a key, e.g. http://127.0.0.1:8002/v1. "
                        "Defaults to OPENAI_BASE_URL with OPENAI_API_KEY.")
    parser.add_argument("--data", type=Path, required=True, help="Benchmark folder, e.g. data/UI2Code-Real.")
    parser.add_argument("--output", type=Path, required=True, help="Folder for this round.")
    parser.add_argument("--prev", type=Path, help="Previous round folder (naive and rubse).")
    parser.add_argument("--workers", type=_positive, default=8, help="Samples processed concurrently.")
    parser.add_argument("--attempts", type=_positive, default=3, help="Tries per model call.")
    parser.add_argument("--max-tokens", type=_positive, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--limit", type=_positive, help="Use only the first N samples.")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args()
    load_dotenv(args.env_file)

    samples = load_samples(args.data)[: args.limit]
    out_file = args.output / "output.jsonl"
    done = {record["id"] for record in read_jsonl(out_file)}
    todo = [sample for sample in samples if sample.id not in done]

    histories: dict[str, list[Rubric]] = {}
    if args.method != "direct":
        if args.prev is None:
            parser.error(f"--prev is required for --method {args.method}")
        if not (args.prev / "output.jsonl").is_file():
            raise SystemExit(f"No previous round in {args.prev}. Run it first.")
        histories = {record["id"]: record.get("history", []) for record in read_jsonl(args.prev / "output.jsonl")}
        ready = [
            sample for sample in todo
            if (args.prev / "html" / f"{sample.id}.html").is_file()
            and (args.prev / "images" / f"{sample.id}.png").is_file()
        ]
        for sample in todo:
            if sample not in ready:
                print(f"Skipping {sample.id}: no HTML or rendering in {args.prev}", flush=True)
        todo = ready

    print(f"{args.method} -> {out_file}: {len(done)} done, {len(todo)} to run", flush=True)
    if not todo:
        return
    client = executor(args.model, args.base_url, args.max_tokens)
    args.output.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    failed: list[str] = []

    def work(sample: DatasetSample) -> None:
        try:
            record = run_sample(sample, args.method, client, args.prev, histories.get(sample.id, []), args.attempts)
        except FatalRequestError:
            raise
        except Exception as error:  # Keep going; rerunning the round retries this sample.
            print(f"Failed {sample.id}: {error}", flush=True)
            with lock:
                failed.append(sample.id)
            return
        with lock, out_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Wrote {sample.id}", flush=True)

    pool = ThreadPoolExecutor(max_workers=args.workers)
    try:
        for future in as_completed([pool.submit(work, sample) for sample in todo]):
            future.result()
    except FatalRequestError as error:
        pool.shutdown(wait=False, cancel_futures=True)
        raise SystemExit(f"RubSE: {error}") from None
    pool.shutdown()

    if failed:
        print(f"{len(failed)} of {len(todo)} samples failed. Rerun the same command to retry them.", flush=True)
        if len(failed) == len(todo):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
