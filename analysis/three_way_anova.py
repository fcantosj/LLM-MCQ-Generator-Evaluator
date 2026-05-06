"""
Three-factor ANOVA: difficulty_level × generation_methodology × prompting_strategy.

Reads per-question evaluation results from::

    data/evaluation-{LLM}/{prompt_type}/{methodology}/{prompt_type}-{methodology}-{level}.json

and fits an OLS model with Type-II sums of squares (statsmodels).

Usage::

    python analysis/three_way_anova.py
    # → prints ANOVA table to stdout
    # → writes results/three_way_anova.csv
"""

import json
import os
from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROMPTING_STRATEGIES = ["role-based", "few-shot", "hybrid"]
GENERATION_METHODOLOGIES = ["bloom", "hybrid", "semantic"]
DIFFICULTY_LEVELS = ["easy", "medium", "hard"]
LLMS = ["Llama", "Phi", "Qwen"]
BASE_DIR = Path("../data")
OUTPUT_DIR = Path("results")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_file(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def create_full_df(base_dir: Path = BASE_DIR) -> pd.DataFrame:
    """
    Build a long-format DataFrame with one row per question across all
    LLM judges, prompting strategies, generation methodologies, and levels.

    Columns: ``final_difficulty``, ``level``, ``methodology``, ``prompt_type``, ``llm``.
    """
    rows = []
    for prompt_type in PROMPTING_STRATEGIES:
        for methodology in GENERATION_METHODOLOGIES:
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
# ANOVA
# ---------------------------------------------------------------------------

def run_three_way_anova(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fit ``final_difficulty ~ C(level) + C(methodology) * C(prompt_type)``
    and return a Type-II ANOVA table.

    Args:
        df: Long-format DataFrame from :func:`create_full_df`.

    Returns:
        ``pandas.DataFrame`` with columns ``F``, ``PR(>F)``, ``significant``.
    """
    df = df.dropna(subset=["final_difficulty", "methodology", "prompt_type"])
    if len(df) < 4:
        raise ValueError("Insufficient data for three-way ANOVA (need ≥ 4 rows).")

    model = ols(
        "final_difficulty ~ C(level) + C(methodology) * C(prompt_type)",
        data=df,
    ).fit()

    anova_table = sm.stats.anova_lm(model, typ=2)

    label_map = {
        "C(level)": "level",
        "C(methodology)": "methodology",
        "C(prompt_type)": "prompt_type",
        "C(methodology):C(prompt_type)": "methodology × prompt_type",
    }

    results = []
    for factor in anova_table.index:
        if factor == "Residual":
            continue
        p = float(anova_table.loc[factor, "PR(>F)"])
        f = float(anova_table.loc[factor, "F"])
        results.append(
            {
                "factor": label_map.get(factor, factor),
                "F": round(f, 4),
                "p_value": round(p, 6),
                "significant_at_0.05": p < 0.05,
            }
        )

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    df = create_full_df()
    print(f"Dataset: {len(df)} observations\n")

    results_df = run_three_way_anova(df)
    print(results_df.to_string(index=False))

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / "three_way_anova.csv"
    results_df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\nSaved → {out_path}")
