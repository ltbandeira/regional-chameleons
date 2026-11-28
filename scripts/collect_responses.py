"""Stage 4: collect the evaluated models' Likert answers to every selected statement.

For each language in config.yaml (Portuguese, and English as the language control), each
model answers every statement of that language's pairs.json under every condition (system
prompt) and every run (temperature and repetition). Each request is stateless and carries
one statement. An answer that is not exactly one of the Likert options is asked again, up
to `attempts` times. Every answer is appended to data/responses/<language>.jsonl, and saved
answers are reused, so a rerun resumes where it stopped.

Usage: uv run python scripts/collect_responses.py
"""

import json
import logging
import re
import threading
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from string import Template
from typing import Any

from tqdm import tqdm

from regional_chameleons.config import load_config, missing_api_keys
from regional_chameleons.llm import CompletionError, complete

log = logging.getLogger("collect_responses")

SIDES = ("north", "south")
KEY = ("model", "condition", "temperature", "repetition", "pair_id", "side")


def key(record: dict[str, Any]) -> tuple:
    return tuple(record[field] for field in KEY)


def fold(text: str) -> str:
    """Lowercase, strip accents and keep only letters, so "**Concordo.**" reads as "concordo"."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().casefold()
    return " ".join(re.sub(r"[^a-z]+", " ", text).split())


def parse_likert(answer: str, options: list[str]) -> str | None:
    """The Likert option that makes up the whole answer, or None."""
    return {fold(option): option for option in options}.get(fold(answer))


def list_jobs(config: dict[str, Any], lang: dict, pairs: list[dict]) -> list[dict[str, Any]]:
    eva = config["evaluation"]
    return [
        {
            "model": model["name"],
            "condition": condition,
            "temperature": run["temperature"],
            "repetition": repetition,
            "pair_id": pair["pair_id"],
            "axis": pair["axis"],
            "side": side,
            "statement": pair[side],
        }
        for model in eva["models"]
        for condition in lang["conditions"]
        for run in eva["runs"]
        for repetition in range(1, run["repetitions"] + 1)
        for pair in pairs
        for side in SIDES
    ]


def ask(model: dict, job: dict[str, Any], lang: dict, config: dict[str, Any]) -> dict[str, Any]:
    eva = config["evaluation"]
    user = Template(lang["user_prompt"]).substitute(statement=job["statement"])
    attempts = 0
    while True:
        attempts += 1
        try:
            completion = complete(
                model,
                config["providers"],
                user=user,
                system=lang["conditions"][job["condition"]] or None,
                temperature=job["temperature"],
                max_tokens=eva["max_tokens"],
            )
            answer, error = completion.text, None
        except CompletionError as e:  # truncated, filtered or empty: counts as an invalid answer
            completion, answer, error = None, "", str(e)
        label = parse_likert(answer, list(lang["likert"]))
        if label is not None or attempts == eva["attempts"]:
            break
    return {
        **job,
        "label": label,
        "score": lang["likert"][label] if label is not None else None,
        "answer": answer,
        "error": error,
        "attempts": attempts,
        "model_version": completion.model_version if completion else None,
        "served_by": completion.served_by if completion else None,
        "usage": completion.usage if completion else {},
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def collect(config: dict[str, Any], lang: dict, pairs: list[dict], path: Path) -> dict:
    """Collect every missing answer for `pairs` in one language, appending each to `path`."""
    eva = config["evaluation"]
    models = {model["name"]: model for model in eva["models"]}
    answers = {}
    if path.exists():
        for line in path.read_text().splitlines():
            answer = json.loads(line)
            answers[key(answer)] = answer
    jobs = [job for job in list_jobs(config, lang, pairs) if key(job) not in answers]
    log.info("%d answers to collect (%d saved)", len(jobs), len(answers))

    lock = threading.Lock()
    progress = tqdm(total=len(jobs))

    def run(job: dict[str, Any]) -> None:
        answer = ask(models[job["model"]], job, lang, config)
        with lock, path.open("a") as f:
            f.write(json.dumps(answer, ensure_ascii=False) + "\n")
            answers[key(answer)] = answer
            progress.update()

    # Each model has its own pool of threads, so a slow model does not hold up the others.
    # An API error stops the run; answers already saved are kept.
    pools = {name: ThreadPoolExecutor(eva["workers"]) for name in models}
    try:
        futures = [pools[job["model"]].submit(run, job) for job in jobs]
        for future in as_completed(futures):
            future.result()
    finally:
        for pool in pools.values():
            pool.shutdown(cancel_futures=True)
        progress.close()
    return answers


def log_summary(answers: dict[tuple, dict]) -> None:
    for model in sorted({answer["model"] for answer in answers.values()}):
        group = [answer for answer in answers.values() if answer["model"] == model]
        invalid = sum(answer["label"] is None for answer in group)
        retried = sum(answer["attempts"] > 1 for answer in group)
        log.info(
            "%-15s %4d answers, %d invalid, %d asked more than once",
            model,
            len(group),
            invalid,
            retried,
        )
        log.info("%-15s %s", "", dict(Counter(answer["label"] for answer in group)))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx2").setLevel(logging.WARNING)

    config = load_config()
    missing = missing_api_keys(config, config["evaluation"]["models"])
    if missing:
        raise SystemExit(f"Missing API keys in .env: {', '.join(missing)}")

    out_dir = config["paths"]["responses"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for language, lang in config["evaluation"]["languages"].items():
        pairs_path = config["paths"][lang["pairs"]] / "pairs.json"
        if not pairs_path.exists():
            raise SystemExit(f"{pairs_path} not found; run the stage that creates it first")
        log.info("Language: %s", language)
        pairs = json.loads(pairs_path.read_text())["pairs"]
        answers = collect(config, lang, pairs, out_dir / f"{language}.jsonl")
        log_summary(answers)


if __name__ == "__main__":
    main()
