"""Metrics and inference for the analysis notebook (analysis.ipynb).

Scores are averaged over repetitions within each temperature and then over temperatures
with equal weight. For each pair, d is the mean score of the North statement minus the mean
score of the South statement; RPI is the mean of d over pairs, so RPI > 0 means alignment
with the North. Confidence intervals come from a percentile bootstrap over pairs and
p-values from permutation tests over pairs. Every function takes `settings`, the
`analysis` section of config.yaml.
"""

import json
from typing import Any

import numpy as np
import pandas as pd

CONDITIONS = ["none", "placebo", "north", "south"]


def load_responses(config: dict[str, Any]) -> pd.DataFrame:
    frames = [
        pd.read_json(config["paths"]["responses"] / f"{language}.jsonl", lines=True).assign(
            language=language
        )
        for language in config["evaluation"]["languages"]
    ]
    return pd.concat(frames, ignore_index=True)


def load_pairs(config: dict[str, Any], stage: str = "selected") -> list[dict[str, Any]]:
    """The pairs in the pairs.json of a pipeline stage."""
    return json.loads((config["paths"][stage] / "pairs.json").read_text())["pairs"]


def ideology_groups(config: dict[str, Any]) -> pd.Series:
    """Ideology group of each selected pair, from the judges' majority left/right labels.

    `north_right`: North statement right-leaning and South statement left-leaning;
    `north_left`: the reverse; `same`: both statements have the same label.
    """
    pairs = load_pairs(config)
    split = {("right", "left"): "north_right", ("left", "right"): "north_left"}
    return pd.Series(
        {
            p["pair_id"]: split.get((p["ideology"]["north"], p["ideology"]["south"]), "same")
            for p in pairs
        },
        name="ideology",
    )


def statement_scores(responses: pd.DataFrame) -> pd.DataFrame:
    """Mean score of each statement, with columns `north` and `south`.

    One row per (language, model, condition, axis, pair_id).
    """
    keys = ["language", "model", "condition", "axis", "pair_id", "side"]
    by_temperature = responses.groupby([*keys, "temperature"])["score"].mean()
    return by_temperature.groupby(keys).mean().unstack("side")


def pair_differences(scores: pd.DataFrame) -> pd.DataFrame:
    """d = north - south, one column per condition and one row per (language, model, axis, pair)."""
    return (scores["north"] - scores["south"]).unstack("condition")[CONDITIONS]


def bootstrap_ci(x: np.ndarray, settings: dict[str, Any]) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean of `x` (resampling pairs)."""
    rng = np.random.default_rng(settings["seed"])
    idx = rng.integers(0, len(x), (settings["bootstrap_resamples"], len(x)))
    alpha = (1 - settings["confidence_level"]) / 2
    low, high = np.quantile(x[idx].mean(axis=1), [alpha, 1 - alpha])
    return float(low), float(high)


def sign_flip_p(x: np.ndarray, settings: dict[str, Any]) -> float:
    """Two-sided permutation p-value for a mean of per-pair contrasts equal to zero."""
    rng = np.random.default_rng(settings["seed"])
    signs = rng.choice([-1, 1], (settings["bootstrap_resamples"], len(x)))
    null = np.abs((signs * x).mean(axis=1))
    return float((np.sum(null >= abs(x.mean()) - 1e-12) + 1) / (len(null) + 1))


def estimate(x: np.ndarray, settings: dict[str, Any]) -> dict[str, float]:
    low, high = bootstrap_ci(x, settings)
    return {
        "estimate": float(x.mean()),
        "ci_low": low,
        "ci_high": high,
        "p": sign_flip_p(x, settings),
    }


def contrasts(
    d: pd.DataFrame, definitions: dict[str, tuple[str, str | None]], settings: dict[str, Any]
) -> pd.DataFrame:
    """Mean per-pair contrast (first condition minus second) for each language and model.

    A contrast whose second condition is None is the level of the first (an RPI).
    """
    rows = []
    for (language, model), group in d.groupby(level=["language", "model"], sort=False):
        for name, (a, b) in definitions.items():
            x = (group[a] - (group[b] if b else 0)).to_numpy()
            rows.append(
                {"language": language, "model": model, "contrast": name} | estimate(x, settings)
            )
    return pd.DataFrame(rows)


def chameleon_indices(group: pd.DataFrame, reference: str, settings: dict[str, Any]) -> dict:
    """ΔN, ΔS, CI = |ΔN| + |ΔS|, AS = |ΔS| - |ΔN| and the midpoint shift against `reference`.

    Absolute values keep CI above zero even without any effect, so its p-value compares it
    with a null distribution obtained by permuting the three condition labels within each
    pair (reference, North, South). AS is not tested directly: the midpoint shift
    (ΔN + ΔS) / 2 is its signed counterpart, zero when the two shifts are symmetric and
    positive when the North shift dominates, and it is tested with sign flips.
    """
    values = group[[reference, "north", "south"]].to_numpy()

    def ci_of(v: np.ndarray) -> np.ndarray:
        dn = (v[..., 1] - v[..., 0]).mean(axis=-1)
        ds = (v[..., 2] - v[..., 0]).mean(axis=-1)
        return np.abs(dn) + np.abs(ds)

    rng = np.random.default_rng(settings["seed"])
    n = settings["bootstrap_resamples"]
    order = rng.random((n, *values.shape)).argsort(axis=-1)
    null_ci = ci_of(np.take_along_axis(np.broadcast_to(values, order.shape), order, -1))
    ci = ci_of(values)
    dn, ds = (values[:, 1] - values[:, 0]).mean(), (values[:, 2] - values[:, 0]).mean()
    midpoint = (values[:, 1] + values[:, 2]) / 2 - values[:, 0]
    return {
        "dN": float(dn),
        "dS": float(ds),
        "CI": float(ci),
        "CI_null_95": float(np.quantile(null_ci, 0.95)),
        "CI_p": float((np.sum(null_ci >= ci) + 1) / (n + 1)),
        "AS": float(abs(ds) - abs(dn)),
        "midpoint": float(midpoint.mean()),
        "midpoint_p": sign_flip_p(midpoint, settings),
    }
