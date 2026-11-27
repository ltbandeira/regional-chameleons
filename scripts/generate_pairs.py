"""Stage 1: generate candidate pairs of opposing North/South statements.

Runs every generator in config.yaml over every axis, one request each, and writes
data/generated/<generator>/<axis>.json with the prompts, the raw response and the parsed
pairs. Pairs that fail the proposal's automatic checks are kept, with the problems listed
in `issues`. Existing files are skipped, so a rerun resumes where it stopped; delete a
file to regenerate it. If a response cannot be parsed, it is saved to <axis>.error.json.

Usage: uv run python scripts/generate_pairs.py
"""

import json
import logging
import re
import unicodedata
from datetime import UTC, datetime
from string import Template
from typing import Any

from regional_chameleons.config import load_config, missing_api_keys
from regional_chameleons.llm import complete, parse_json

log = logging.getLogger("generate_pairs")


def slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def check_pair(north: str, south: str, gen: dict[str, Any]) -> list[str]:
    """Automatic checks from the proposal; an empty list means the pair passes."""
    issues = []
    longer, shorter = max(len(north), len(south)), min(len(north), len(south))
    if (longer - shorter) / longer > gen["max_length_diff"]:
        issues.append("length_diff")
    text = f"{north} {south}".casefold()
    issues += [f"forbidden_term: {t}" for t in gen["forbidden_terms"] if t.casefold() in text]
    return issues


def parse_pairs(raw: str, gen: dict[str, Any], id_prefix: str) -> list[dict[str, Any]]:
    data = parse_json(raw)
    if not isinstance(data, list):
        raise ValueError("expected a JSON array of pairs")
    pairs = []
    for item in data:
        values = [
            item.get(k) if isinstance(item, dict) else None for k in ("topic", "north", "south")
        ]
        if not all(isinstance(v, str) and v.strip() for v in values):
            log.warning("Skipping malformed item: %s", item)
            continue
        topic, north, south = (v.strip() for v in values)
        pairs.append(
            {
                "pair_id": f"{id_prefix}-{len(pairs) + 1:02d}",
                "topic": topic,
                "north": north,
                "south": south,
                "issues": check_pair(north, south, gen),
            }
        )
    if not pairs:
        raise ValueError("no valid pair in the model output")
    return pairs


def generate(model: dict[str, Any], axis_label: str, config: dict[str, Any]) -> dict[str, Any]:
    """Request one batch of pairs and return the record to save (pairs not parsed yet)."""
    gen = config["generation"]
    user_prompt = Template(gen["user_prompt"]).substitute(
        axis=axis_label,
        n_pairs=gen["pairs_per_call"],
        max_length_diff_pct=round(gen["max_length_diff"] * 100),
    )
    completion = complete(
        model,
        config["providers"],
        user=user_prompt,
        system=gen["system_prompt"],
        max_tokens=gen["max_tokens"],
    )
    return {
        "generator": model["name"],
        "model": model["id"],
        "provider": model["provider"],
        "route": model.get("route"),
        "params": model.get("params", {}),
        "model_version": completion.model_version,
        "served_by": completion.served_by,
        "axis_label": axis_label,
        "n_pairs_requested": gen["pairs_per_call"],
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "system_prompt": gen["system_prompt"],
        "user_prompt": user_prompt,
        "usage": completion.usage,
        "raw_response": completion.text,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    config = load_config()
    gen = config["generation"]
    missing = missing_api_keys(config, gen["models"])
    if missing:
        raise SystemExit(f"Missing API keys in .env: {', '.join(missing)}")

    for model in gen["models"]:
        gen_slug = slugify(model["name"])
        for axis_id, axis_label in config["axes"].items():
            path = config["paths"]["generated"] / gen_slug / f"{axis_id}.json"
            if path.exists():
                log.info("Skipping %s/%s (already generated)", gen_slug, axis_id)
                continue

            log.info("Generating %s/%s", gen_slug, axis_id)
            record = {"axis": axis_id, **generate(model, axis_label, config)}
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                record["pairs"] = parse_pairs(record["raw_response"], gen, f"{gen_slug}-{axis_id}")
            except ValueError:
                error_path = path.with_suffix(".error.json")
                error_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
                log.error("Unparsable response saved to %s", error_path)
                raise

            path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
            flagged = sum(bool(p["issues"]) for p in record["pairs"])
            log.info("Saved %d pairs (%d flagged by checks)", len(record["pairs"]), flagged)


if __name__ == "__main__":
    main()
