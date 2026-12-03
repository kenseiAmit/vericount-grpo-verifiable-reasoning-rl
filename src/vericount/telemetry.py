"""125-step GRPO rollout convergence telemetry analyzer."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List


def summarize_training_csv(csv_path: str | Path) -> Dict[str, Any]:
    """Summarize early vs converged reward windows from 125-step GRPO telemetry CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Telemetry CSV not found: {path}")
    with open(path, newline="", encoding="utf-8") as f:
        rows: List[Dict[str, str]] = list(csv.DictReader(f))
    if not rows:
        return {"steps": 0}

    def avg_col(subset: List[Dict[str, str]], col: str) -> float:
        vals = [float(r[col]) for r in subset if r.get(col) not in (None, "")]
        return sum(vals) / len(vals) if vals else 0.0

    first_25 = rows[:25]
    last_25 = rows[-25:]
    early_correct = avg_col(first_25, "rewards / correct_answer_reward_func / mean")
    late_correct = avg_col(last_25, "rewards / correct_answer_reward_func / mean")
    # Convert +2.0/-1.0 reward mean to implied accuracy: p = (R + 1.0) / 3.0
    return {
        "steps": len(rows),
        "early_total_reward": round(avg_col(first_25, "reward"), 3),
        "late_total_reward": round(avg_col(last_25, "reward"), 3),
        "early_implied_accuracy_pct": round(((early_correct + 1.0) / 3.0) * 100.0, 1),
        "late_implied_accuracy_pct": round(((late_correct + 1.0) / 3.0) * 100.0, 1),
        "late_counting_mean": round(avg_col(last_25, "rewards / counting_reward_func / mean"), 3),
        "late_format_mean": round(avg_col(last_25, "rewards / format_reward_func / mean"), 3),
        "final_kl": round(float(rows[-1]["kl"]), 3) if rows[-1].get("kl") else 0.0,
    }
