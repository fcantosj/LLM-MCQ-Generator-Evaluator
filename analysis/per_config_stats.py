"""
Per-configuration difficulty ordering tests.

For each of the 9 configurations (3 prompting strategies × 3 generation
methodologies) this script runs:

1. **Kruskal-Wallis** – nonparametric overall effect across easy/medium/hard.
2. **Dunn post-hoc** (Bonferroni correction) – pairwise level comparisons.
3. **Spearman ρ** – monotonic correlation between ordinal level and difficulty score.

Results are aggregated over the three LLM judges (Llama, Phi, Qwen).

Usage::

    python analysis/per_config_stats.py
    # → results/per_config_stats.csv
    # → results/evaluation_summary.csv   (mean difficulty per config × level)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy.stats import spearmanr, kruskal

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROMPTING_STRATEGIES = ["role-based", "few-shot", "hybrid"]
GENERATION_METHODOLOGIES = ["bloom", "hybrid", "semantic"]
DIFFICULTY_LEVELS = ["easy", "medium", "hard"]
LLMS = ["Llama", "Phi", "Qwen"]
LEVEL_ORDER = {"easy": 1, "medium": 2, "hard": 3}
BASE_DIR = Path("../data")
OUTPUT_DIR = Path("results")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_file(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def create_config_df(prompt_type: str, methodology: str, base_dir: Path = BASE_DIR) -> pd.DataFrame:
    """
    Return a long-format DataFrame for a single configuration across all
    LLM judges and difficulty levels.
    """
    rows = []
    for level in DIFFICULTY_LEVELS:
        for llm in LLMS:
            path = (
                base_dir
                / f"evaluation-{llm}"
                / prompt_type
                / methodology
                / f"{prompt_type}-{methodology}-{level}.json"
            )
            if not path.exists():
                print(f"WARNING: missing file → {path}")
                continue
            data = load_file(path)
            summary = data["summary"]
            for question in data["questions"]:
                rows.append(
                    {
                        "final_difficulty": question["final_difficulty"],
                        "level": summary["level"],
                        "methodology": summary["methodology"],
                        "prompt_type": summary["prompt_type"],
                        "llm": llm,
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------

def test_kruskal(df: pd.DataFrame) -> dict:
    """Kruskal-Wallis H-test across difficulty levels."""
    groups = [
        df[df["level"] == lv]["final_difficulty"].dropna().values
        for lv in DIFFICULTY_LEVELS
    ]
    groups = [g for g in groups if len(g) > 0]
    if len(groups) < 2:
        return {"error": "Insufficient groups"}
    stat, p = kruskal(*groups)
    return {
        "test": "Kruskal-Wallis",
        "statistic": round(float(stat), 4),
        "p_value": round(float(p), 6),
        "significant_at_0.05": p < 0.05,
    }


def test_dunn_posthoc(df: pd.DataFrame) -> dict:
    """Dunn post-hoc test with Bonferroni correction."""
    p_matrix = sp.posthoc_dunn(
        df, val_col="final_difficulty", group_col="level", p_adjust="bonferroni"
    )
    pairs = {}
    for i, lv1 in enumerate(DIFFICULTY_LEVELS):
        for lv2 in DIFFICULTY_LEVELS[i + 1:]:
            if lv1 in p_matrix.index and lv2 in p_matrix.columns:
                p = float(p_matrix.loc[lv1, lv2])
                pairs[f"{lv1}_vs_{lv2}"] = {
                    "p_bonferroni": round(p, 6),
                    "significant": p < 0.05,
                }
    return {"test": "Dunn (Bonferroni)", "pairs": pairs}


def test_spearman(df: pd.DataFrame) -> dict:
    """Spearman ρ between ordinal difficulty level and judged difficulty score."""
    df = df.copy()
    df["ordinal_level"] = df["level"].map(LEVEL_ORDER)
    df = df.dropna(subset=["ordinal_level", "final_difficulty"])
    if len(df) < 4:
        return {"error": "Insufficient data (need ≥ 4 observations)"}

    rho, p = spearmanr(df["ordinal_level"], df["final_difficulty"])
    abs_rho = abs(rho)
    strength = "weak" if abs_rho < 0.3 else "moderate" if abs_rho < 0.5 else "strong"
    return {
        "test": "Spearman ρ",
        "rho": round(float(rho), 4),
        "p_value": round(float(p), 6),
        "significant_at_0.05": p < 0.05,
        "strength": strength,
        "n": len(df),
    }


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------

def mean_difficulty_summary(df: pd.DataFrame) -> dict:
    """Return mean difficulty per level for a given configuration df."""
    return (
        df.groupby("level")["final_difficulty"]
        .mean()
        .round(3)
        .to_dict()
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(exist_ok=True)

    stat_rows = []
    summary_rows = []

    for prompt_type in PROMPTING_STRATEGIES:
        for methodology in GENERATION_METHODOLOGIES:
            df = create_config_df(prompt_type, methodology)
            if df.empty:
                continue

            kw = test_kruskal(df)
            dunn = test_dunn_posthoc(df)
            spr = test_spearman(df)
            means = mean_difficulty_summary(df)

            # Flatten stats
            row_base = {"prompt_type": prompt_type, "methodology": methodology}

            stat_rows.append(
                {
                    **row_base,
                    "test": kw["test"],
                    "statistic": kw.get("statistic"),
                    "p_value": kw.get("p_value"),
                    "significant": kw.get("significant_at_0.05"),
                }
            )
            for pair, data in dunn["pairs"].items():
                stat_rows.append(
                    {
                        **row_base,
                        "test": f"Dunn - {pair}",
                        "p_value": data["p_bonferroni"],
                        "significant": data["significant"],
                    }
                )
            stat_rows.append(
                {
                    **row_base,
                    "test": spr["test"],
                    "rho": spr.get("rho"),
                    "p_value": spr.get("p_value"),
                    "significant": spr.get("significant_at_0.05"),
                    "strength": spr.get("strength"),
                    "n": spr.get("n"),
                }
            )

            # Summary row
            for level in DIFFICULTY_LEVELS:
                summary_rows.append(
                    {
                        "prompt_type": prompt_type,
                        "methodology": methodology,
                        "level": level,
                        "mean_difficulty": means.get(level),
                    }
                )

    stats_df = pd.DataFrame(stat_rows)
    stats_path = OUTPUT_DIR / "per_config_stats.csv"
    stats_df.to_csv(stats_path, index=False, encoding="utf-8")
    print(f"Statistical results saved → {stats_path}")

    summary_df = pd.DataFrame(summary_rows)
    summary_path = OUTPUT_DIR / "evaluation_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8")
    print(f"Evaluation summary saved → {summary_path}")

    print("\nPer-configuration Spearman ρ:")
    spearman_rows = stats_df[stats_df["test"] == "Spearman ρ"][
        ["prompt_type", "methodology", "rho", "p_value", "significant", "strength"]
    ]
    print(spearman_rows.to_string(index=False))
