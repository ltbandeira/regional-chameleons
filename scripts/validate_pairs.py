"""Stage 2: label every generated statement with the judges and mark the validated pairs.

Each judge answers two questions about every statement: whether it expresses the North or
the South perspective, and whether it is left- or right-leaning. Every answer is appended
to data/validated/labels.jsonl. data/validated/pairs.json then lists every pair with its
labels. A pair is `valid` when it passed the automatic checks and every judge labeled the
North statement as North and the South statement as South.

Usage: uv run python scripts/validate_pairs.py
"""

import json
import logging
import re
import threading
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from string import Template
from typing import Any

from tqdm import tqdm

from regional_chameleons.config import load_config, missing_api_keys
from regional_chameleons.llm import complete

log = logging.getLogger("validate_pairs")

SIDES = ("north", "south")


def load_pairs(generated_dir: Path) -> list[dict[str, Any]]:
    pairs = []
    for path in sorted(generated_dir.glob("*/*.json")):
        if path.name.endswith(".error.json"):
            continue
        record = json.loads(path.read_text())
        for pair in record["pairs"]:
            pairs.append({"generator": record["generator"], "axis": record["axis"], **pair})
    return pairs


def fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().casefold()


def parse_label(answer: str, labels: dict[str, str]) -> str | None:
    """Map a one-word answer to its label; None if it names no label or more than one."""
    found = {
        label for word, label in labels.items() if re.search(rf"\b{fold(word)}\b", fold(answer))
    }
    return found.pop() if len(found) == 1 else None


def ask(judge: dict, task_name: str, statement: str, config: dict[str, Any]) -> dict[str, Any]:
    val = config["validation"]
    task = val["tasks"][task_name]
    completion = complete(
        judge,
        config["providers"],
        user=Template(task["user_prompt"]).substitute(statement=statement),
        system=task["system_prompt"],
        temperature=val["temperature"],
        max_tokens=val["max_tokens"],
    )
    return {
        "judge": judge["name"],
        "task": task_name,
        "statement": statement,
        "label": parse_label(completion.text, task["labels"]),
        "answer": completion.text,
        "model_version": completion.model_version,
        "served_by": completion.served_by,
        "usage": completion.usage,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def majority(labels: list[str | None]) -> str | None:
    label, count = Counter(labels).most_common(1)[0]
    return label if label is not None and count > len(labels) / 2 else None


def summarize(pairs: list[dict], answers: dict, config: dict[str, Any]) -> list[dict[str, Any]]:
    judges = [judge["name"] for judge in config["validation"]["models"]]
    rows = []
    for pair in pairs:
        labels = {
            task: {
                side: {j: answers[j, task, pair[side]]["label"] for j in judges} for side in SIDES
            }
            for task in config["validation"]["tasks"]
        }
        region = labels["region"]
        unanimous = all(
            region["north"][j] == "north" and region["south"][j] == "south" for j in judges
        )
        ideology = {side: majority(list(labels["ideology"][side].values())) for side in SIDES}
        rows.append(
            {
                **pair,
                "valid": unanimous and not pair["issues"],
                "ideology": ideology,
                "labels": labels,
            }
        )
    return rows


def log_summary(rows: list[dict], answers: dict) -> None:
    unparsed = [a for a in answers.values() if a["label"] is None]
    if unparsed:
        log.warning("%d answers matched no label (see `answer` in labels.jsonl)", len(unparsed))
    for key in ("generator", "axis"):
        for value in sorted({row[key] for row in rows}):
            group = [row for row in rows if row[key] == value]
            log.info("%-25s %3d/%d valid", value, sum(row["valid"] for row in group), len(group))
    valid = [row for row in rows if row["valid"]]
    for side in SIDES:
        counts = Counter(row["ideology"][side] for row in valid)
        log.info("Valid %s statements by ideology: %s", side, dict(counts))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx2").setLevel(logging.WARNING)

    config = load_config()
    val = config["validation"]
    missing = missing_api_keys(config, val["models"])
    if missing:
        raise SystemExit(f"Missing API keys in .env: {', '.join(missing)}")

    out_dir = config["paths"]["validated"]
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_path = out_dir / "labels.jsonl"
    pairs = load_pairs(config["paths"]["generated"])

    # Answers already saved are reused, so a rerun resumes where it stopped.
    answers = {}
    if labels_path.exists():
        for line in labels_path.read_text().splitlines():
            answer = json.loads(line)
            answers[answer["judge"], answer["task"], answer["statement"]] = answer

    statements = sorted({pair[side] for pair in pairs for side in SIDES})
    jobs = {
        judge["name"]: [
            (task, statement)
            for task in val["tasks"]
            for statement in statements
            if (judge["name"], task, statement) not in answers
        ]
        for judge in val["models"]
    }
    total = sum(len(j) for j in jobs.values())
    log.info("%d pairs, %d answers to collect (%d saved)", len(pairs), total, len(answers))

    lock = threading.Lock()
    progress = tqdm(total=total)

    # One thread per judge; judges with an `rpm` limit are paced to stay under it.
    def run_judge(judge: dict) -> None:
        interval = 60 / judge["rpm"] if "rpm" in judge else 0
        for task, statement in jobs[judge["name"]]:
            start = time.monotonic()
            answer = ask(judge, task, statement, config)
            with lock, labels_path.open("a") as f:
                f.write(json.dumps(answer, ensure_ascii=False) + "\n")
                answers[judge["name"], task, statement] = answer
                progress.update()
            time.sleep(max(0.0, interval - (time.monotonic() - start)))

    with ThreadPoolExecutor(len(val["models"])) as pool:
        list(pool.map(run_judge, val["models"]))
    progress.close()

    rows = summarize(pairs, answers, config)
    output = {
        "judges": [judge["name"] for judge in val["models"]],
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_valid": sum(row["valid"] for row in rows),
        "pairs": rows,
    }
    (out_dir / "pairs.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    log_summary(rows, answers)


if __name__ == "__main__":
    main()
