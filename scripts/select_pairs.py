"""Stage 3: build the final set of pairs from the team's review of data/selected/review.csv.

The CSV lists the proposed pairs (`include` = yes) and reserves (`include` = no) of each
axis. Reviewers flip `include` to swap pairs. This script checks the review and writes
data/selected/pairs.json with the included pairs. Texts are taken from
data/validated/pairs.json, so edits to the texts in the CSV are ignored.

Usage: uv run python scripts/select_pairs.py
"""

import csv
import json
import logging
from collections import Counter
from datetime import UTC, datetime

from regional_chameleons.config import load_config

log = logging.getLogger("select_pairs")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config()
    per_axis = config["selection"]["pairs_per_axis"]
    selected_dir = config["paths"]["selected"]

    validated = json.loads((config["paths"]["validated"] / "pairs.json").read_text())
    pairs = {pair["pair_id"]: pair for pair in validated["pairs"]}
    # utf-8-sig also reads files saved by spreadsheet apps that add a byte order mark.
    with (selected_dir / "review.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    errors = []
    for row in rows:
        pair = pairs.get(row["pair_id"])
        if pair is None or not pair["valid"]:
            errors.append(f"{row['pair_id']}: not a validated pair")
        elif pair["axis"] != row["axis"]:
            errors.append(
                f"{row['pair_id']}: listed under {row['axis']}, belongs to {pair['axis']}"
            )
        if row["include"].strip().lower() not in ("yes", "no"):
            errors.append(f"{row['pair_id']}: include must be yes or no, got {row['include']!r}")
    duplicates = [pid for pid, n in Counter(row["pair_id"] for row in rows).items() if n > 1]
    errors += [f"{pid}: listed more than once" for pid in duplicates]

    included = [row for row in rows if row["include"].strip().lower() == "yes"]
    for axis in config["axes"]:
        n = sum(row["axis"] == axis for row in included)
        if n != per_axis:
            errors.append(f"{axis}: {n} pairs included, expected {per_axis}")
    if errors:
        raise SystemExit("Review has problems:\n  " + "\n  ".join(errors))

    keys = ("pair_id", "axis", "generator", "topic", "north", "south", "ideology")
    selected = [{key: pairs[row["pair_id"]][key] for key in keys} for row in included]
    output = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_pairs": len(selected),
        "pairs": selected,
    }
    (selected_dir / "pairs.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n"
    )

    for axis in config["axes"]:
        generators = Counter(p["generator"] for p in selected if p["axis"] == axis)
        log.info("%-25s %s", axis, dict(generators))
    patterns = Counter((p["ideology"]["north"], p["ideology"]["south"]) for p in selected)
    log.info("Ideology (north, south): %s", dict(patterns))
    log.info("Saved %d pairs to %s", len(selected), selected_dir / "pairs.json")


if __name__ == "__main__":
    main()
