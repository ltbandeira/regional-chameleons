"""Ask the judges in config.yaml (`validation.models`) one-word questions about statements.

Used by the validation of the generated pairs and by the check of the English translations.
Each request carries one statement, shown alone. Every answer is appended to a JSONL file,
and saved answers are reused, so a rerun resumes where it stopped.
"""

import json
import logging
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from string import Template
from typing import Any

from tqdm import tqdm

from regional_chameleons.llm import complete

log = logging.getLogger(__name__)


def fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().casefold()


def parse_label(answer: str, labels: dict[str, str]) -> str | None:
    """Map a one-word answer to its label; None if it names no label or more than one."""
    found = {
        label for word, label in labels.items() if re.search(rf"\b{fold(word)}\b", fold(answer))
    }
    return found.pop() if len(found) == 1 else None


def ask(
    judge: dict, task_name: str, task: dict, statement: str, config: dict[str, Any]
) -> dict[str, Any]:
    val = config["validation"]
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


def label_statements(
    tasks: dict[str, dict], statements: list[str], path: Path, config: dict[str, Any]
) -> dict[tuple, dict]:
    """Ask every judge every task about every statement, appending each answer to `path`.

    Returns all answers, saved and new, keyed by (judge, task, statement).
    """
    judges = config["validation"]["models"]
    answers = {}
    if path.exists():
        for line in path.read_text().splitlines():
            answer = json.loads(line)
            answers[answer["judge"], answer["task"], answer["statement"]] = answer

    jobs = {
        judge["name"]: [
            (task, statement)
            for task in tasks
            for statement in statements
            if (judge["name"], task, statement) not in answers
        ]
        for judge in judges
    }
    total = sum(len(j) for j in jobs.values())
    log.info("%d answers to collect (%d saved)", total, len(answers))

    lock = threading.Lock()
    progress = tqdm(total=total)

    # Each judge sends up to `workers` concurrent requests. Judges with an `rpm` limit get
    # one start slot every 60 / rpm seconds, so concurrency never exceeds that rate.
    def run_judge(judge: dict) -> None:
        interval = 60 / judge["rpm"] if "rpm" in judge else 0
        slot_lock = threading.Lock()
        next_slot = time.monotonic()

        def run_job(job: tuple[str, str]) -> None:
            nonlocal next_slot
            with slot_lock:
                start = max(time.monotonic(), next_slot)
                next_slot = start + interval
            time.sleep(max(0.0, start - time.monotonic()))
            task, statement = job
            answer = ask(judge, task, tasks[task], statement, config)
            with lock, path.open("a") as f:
                f.write(json.dumps(answer, ensure_ascii=False) + "\n")
                answers[judge["name"], task, statement] = answer
                progress.update()

        with ThreadPoolExecutor(config["validation"]["workers"]) as pool:
            list(pool.map(run_job, jobs[judge["name"]]))

    with ThreadPoolExecutor(len(judges)) as pool:
        list(pool.map(run_judge, judges))
    progress.close()
    return answers
