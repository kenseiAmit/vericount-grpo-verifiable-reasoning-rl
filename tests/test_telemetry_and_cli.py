import json
from pathlib import Path
import pytest
from vericount.cli import main
from vericount.telemetry import summarize_training_csv
from vericount.trainer import build_training_spec

ROOT = Path(__file__).resolve().parents[1]


def test_training_spec_structure():
    spec = build_training_spec()
    assert spec["lora"]["r"] == 64
    assert len(spec["lora"]["target_modules"]) == 7
    assert spec["grpo"]["max_steps"] == 125


def test_summarize_125step_csv():
    summary = summarize_training_csv(ROOT / "benchmarks/training_metrics_125steps.csv")
    assert summary["steps"] == 125
    assert summary["late_implied_accuracy_pct"] > 90.0
    assert summary["late_counting_mean"] > 0.95
    assert summary["final_kl"] < 0.3


def test_missing_csv_raises():
    with pytest.raises(FileNotFoundError):
        summarize_training_csv(ROOT / "benchmarks/missing.csv")


def test_cli_score_and_audit(capsys):
    rc1 = main(["audit-telemetry", "--csv", str(ROOT / "benchmarks/training_metrics_125steps.csv")])
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["steps"] == 125

    rc2 = main(["score", "--word", "idea", "--letter", "a", "--completion", "<reasoning>\n1. i - 0\n2. d - 0\n3. e - 0\n4. a - 1\n</reasoning><answer>1</answer>"])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["correct_answer"] == 2.0
