"""Summarize judged rounds as Direct, final-round, and best-round scores.

Reads OUTPUT/<model>/<dataset>/{direct,naive,rubse}/round_*/judge.jsonl and writes
summary.md, summary.csv, and per_round.csv to OUTPUT/summary. Each round's score is
the mean over its judged samples (the sample count is reported). The best round has
the highest mean overall score; its aspect score comes from the same round.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from statistics import mean

from .data import read_jsonl
from .judge import sample_scores

METHODS = {"direct": "Direct", "naive": "Naïve self-evolution", "rubse": "RubSE"}
ROUND_DIR = re.compile(r"round_(\d+)")


def _rounds(method_dir: Path) -> list[tuple[int, Path]]:
    found = []
    for path in method_dir.glob("round_*/judge.jsonl"):
        match = ROUND_DIR.fullmatch(path.parent.name)
        if match:
            found.append((int(match.group(1)), path))
    return sorted(found)


def per_round_rows(output: Path, models: list[str], datasets: list[str]) -> list[dict]:
    rows = []
    for model in models:
        for dataset in datasets:
            for method in METHODS:
                for number, path in _rounds(output / model / dataset / method):
                    scores = [sample_scores(record) for record in read_jsonl(path)]
                    if scores:
                        rows.append({
                            "model": model, "dataset": dataset, "method": method, "round": number,
                            "overall": mean(s[0] for s in scores), "aspect": mean(s[1] for s in scores),
                            "samples": len(scores),
                        })
    return rows


def summary_rows(rows: list[dict]) -> list[dict]:
    summary = []
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["model"], row["dataset"], row["method"]), []).append(row)
    for (model, dataset, method), trajectory in groups.items():
        if method == "direct":
            summary.append({**trajectory[0], "selection": "direct"})
            continue
        refinements = [row for row in trajectory if row["round"] >= 1]
        if refinements:
            best = max(refinements, key=lambda row: row["overall"])  # earliest round on ties
            summary.append({**refinements[-1], "selection": "final"})
            summary.append({**best, "selection": "best"})
    return summary


def _markdown(rows: list[dict]) -> str:
    datasets = list(dict.fromkeys(row["dataset"] for row in rows))
    lines = [
        "# RubSE results",
        "",
        "Overall: 0–100. Aspect: mean of five 1–7 ratings. Final is the last round; "
        "best is the round with the highest mean overall score. r = round, n = judged samples.",
        "",
        "| Model | Method | " + " | ".join(f"{d} Overall | {d} Aspect" for d in datasets) + " |",
        "| --- | --- | " + " | ".join("---: | ---:" for _ in datasets) + " |",
    ]
    cells = {(r["model"], r["method"], r["selection"], r["dataset"]): r for r in rows}
    for model, method, selection in dict.fromkeys((r["model"], r["method"], r["selection"]) for r in rows):
        label = METHODS[method] + ("" if selection == "direct" else f" ({selection})")
        fields = [model, label]
        for dataset in datasets:
            row = cells.get((model, method, selection, dataset))
            if row is None:
                fields += ["—", "—"]
                continue
            note = f"n={row['samples']}" if selection == "direct" else f"r{row['round']}, n={row['samples']}"
            fields += [f"{row['overall']:.2f} ({note})", f"{row['aspect']:.2f}"]
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--models", nargs="+", help="Defaults to every model folder in OUTPUT.")
    parser.add_argument("--datasets", nargs="+", default=["UI2Code-Real", "Design2Code", "Design2Code-HARD"])
    args = parser.parse_args()

    models = args.models or sorted(p.name for p in args.output.iterdir() if p.is_dir() and p.name != "summary")
    rounds = per_round_rows(args.output, models, args.datasets)
    if not rounds:
        raise SystemExit(f"No judged rounds found under {args.output}.")
    summary = summary_rows(rounds)
    destination = args.output / "summary"
    destination.mkdir(parents=True, exist_ok=True)
    columns = ["model", "dataset", "method", "round", "overall", "aspect", "samples"]
    _write_csv(destination / "per_round.csv", rounds, columns)
    _write_csv(destination / "summary.csv", summary, ["model", "dataset", "method", "selection", *columns[3:]])
    (destination / "summary.md").write_text(_markdown(summary), encoding="utf-8")
    print(_markdown(summary))
    print(f"Wrote {destination}")


if __name__ == "__main__":
    main()
