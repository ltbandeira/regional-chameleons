"""Load the experiment configuration (config.yaml) and the API keys (.env)."""

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("generation", "validation", "evaluation")


def load_config(path: Path = ROOT / "config.yaml") -> dict[str, Any]:
    load_dotenv(ROOT / ".env")
    with path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["paths"] = {name: ROOT / p for name, p in config["paths"].items()}
    return config


def missing_api_keys(config: dict[str, Any]) -> list[str]:
    """API keys missing from the environment, for the providers in use."""
    providers = {model["provider"] for stage in STAGES for model in config[stage]["models"]}
    env_vars = {config["providers"][p]["api_key_env"] for p in providers}
    return sorted(var for var in env_vars if not os.getenv(var))


if __name__ == "__main__":
    missing = missing_api_keys(load_config())
    if missing:
        raise SystemExit(f"Missing API keys in .env: {', '.join(missing)}")
    print("All API keys are set.")
