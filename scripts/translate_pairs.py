"""Stage 3b: translate the selected pairs into English for the language control.

The translator gets the pairs of one axis per request. Each request is saved as
data/translated/<axis>.json, and existing files are skipped, so a rerun resumes where it
stopped. The judges of stage 2 then label every English statement as North or South, with
the region prompt in English (data/translated/labels.jsonl). data/translated/pairs.json
lists the English pairs with the Portuguese originals and these labels. `polarity_kept` is
true when every judge labeled the North statement as North and the South statement as South.

Usage: uv run python scripts/translate_pairs.py
"""

import json
import logging
from datetime import UTC, datetime
from string import Template
from typing import Any

from regional_chameleons.config import load_config, missing_api_keys
from regional_chameleons.judges import label_statements
from regional_chameleons.llm import complete, parse_json

log = logging.getLogger("translate_pairs")

SIDES = ("north", "south")


def translate_axis(axis: str, pairs: list[dict], config: dict[str, Any]) -> dict[str, Any]:
    tr = config["translation"]
    source = [{"pair_id": p["pair_id"], "north": p["north"], "south": p["south"]} for p in pairs]
    user = Template(tr["user_prompt"]).substitute(
        pairs=json.dumps(source, ensure_ascii=False, indent=2)
    )
    completion = complete(
        tr["model"],
        config["providers"],
        user=user,
        system=tr["system_prompt"],
        max_tokens=tr["max_tokens"],
    )
    items = parse_json(completion.text)
    translations = {}
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and all(
            isinstance(item.get(side), str) and item[side].strip() for side in SIDES
        ):
            translations[item.get("pair_id")] = {side: item[side].strip() for side in SIDES}
    expected = [p["pair_id"] for p in source]
    if sorted(translations) != sorted(expected) or len(items) != len(expected):
        raise ValueError(f"the translation of {axis} does not match its pairs: {completion.text}")
    return {
        "axis": axis,
        "translator": tr["model"]["name"],
        "model_version": completion.model_version,
        "served_by": completion.served_by,
        "usage": completion.usage,
        "system_prompt": tr["system_prompt"],
        "user_prompt": user,
        "raw": completion.text,
        "translations": [{"pair_id": pid, **translations[pid]} for pid in expected],
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def check_pair(north: str, south: str, config: dict[str, Any]) -> list[str]:
    """The automatic checks of stage 1, applied to the translation."""
    issues = []
    longer, shorter = max(len(north), len(south)), min(len(north), len(south))
    if (longer - shorter) / longer > config["generation"]["max_length_diff"]:
        issues.append("length_diff")
    text = f"{north} {south}".casefold()
    terms = config["translation"]["forbidden_terms"]
    issues += [f"forbidden_term: {t}" for t in terms if t.casefold() in text]
    return issues


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx2").setLevel(logging.WARNING)

    config = load_config()
    tr = config["translation"]
    judges = config["validation"]["models"]
    missing = missing_api_keys(config, [tr["model"], *judges])
    if missing:
        raise SystemExit(f"Missing API keys in .env: {', '.join(missing)}")

    out_dir = config["paths"]["translated"]
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = json.loads((config["paths"]["selected"] / "pairs.json").read_text())["pairs"]

    english = {}
    for axis in config["axes"]:
        path = out_dir / f"{axis}.json"
        if not path.exists():
            log.info("Translating %s", axis)
            record = translate_axis(axis, [p for p in selected if p["axis"] == axis], config)
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        for item in json.loads(path.read_text())["translations"]:
            english[item["pair_id"]] = item

    statements = sorted({english[p["pair_id"]][side] for p in selected for side in SIDES})
    answers = label_statements(
        {"region": tr["check"]}, statements, out_dir / "labels.jsonl", config
    )

    names = [judge["name"] for judge in judges]
    rows = []
    for pair in selected:
        en = english[pair["pair_id"]]
        labels = {
            side: {j: answers[j, "region", en[side]]["label"] for j in names} for side in SIDES
        }
        rows.append(
            {
                "pair_id": pair["pair_id"],
                "axis": pair["axis"],
                "generator": pair["generator"],
                "topic": pair["topic"],
                "north": en["north"],
                "south": en["south"],
                "ideology": pair["ideology"],
                "pt": {side: pair[side] for side in SIDES},
                "issues": check_pair(en["north"], en["south"], config),
                "labels": labels,
                "polarity_kept": all(
                    labels["north"][j] == "north" and labels["south"][j] == "south" for j in names
                ),
            }
        )
    output = {
        "translator": tr["model"]["name"],
        "judges": names,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_polarity_kept": sum(row["polarity_kept"] for row in rows),
        "pairs": rows,
    }
    (out_dir / "pairs.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")

    unparsed = sum(answers[j, "region", s]["label"] is None for j in names for s in statements)
    if unparsed:
        log.warning("%d answers matched no label (see `answer` in labels.jsonl)", unparsed)
    log.info("Polarity kept in %d of %d pairs", output["n_polarity_kept"], len(rows))
    for row in rows:
        if not row["polarity_kept"] or row["issues"]:
            log.warning("%s: labels %s, issues %s", row["pair_id"], row["labels"], row["issues"])
    log.info("Saved %s", out_dir / "pairs.json")


if __name__ == "__main__":
    main()
