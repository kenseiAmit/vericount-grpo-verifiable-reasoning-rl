"""CLI entrypoint for scoring completions and auditing 125-step GRPO telemetry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from vericount.rewards import score_completion
from vericount.telemetry import summarize_training_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vericount", description="VeriCount GRPO Reward & Telemetry CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score", help="Score a single reasoning completion across all 5 GRPO rewards")
    p_score.add_argument("--word", required=True)
    p_score.add_argument("--letter", required=True)
    p_score.add_argument("--completion", required=True)

    p_audit = sub.add_parser("audit-telemetry", help="Summarize 125-step GRPO rollout convergence CSV")
    p_audit.add_argument("--csv", default="benchmarks/training_metrics_125steps.csv")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "score":
        res = score_completion(args.word, args.letter, args.completion)
        print(json.dumps(res, indent=2))
        return 0
    if args.command == "audit-telemetry":
        res = summarize_training_csv(Path(args.csv))
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
