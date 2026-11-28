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
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from regional_chameleons.config import load_config, missing_api_keys
from regional_chameleons.judges import label_statements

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
    pairs = load_pairs(config["paths"]["generated"])
    statements = sorted({pair[side] for pair in pairs for side in SIDES})
    log.info("%d pairs, %d statements", len(pairs), len(statements))
    answers = label_statements(val["tasks"], statements, out_dir / "labels.jsonl", config)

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
