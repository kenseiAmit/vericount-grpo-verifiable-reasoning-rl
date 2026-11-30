"""VeriCount: GRPO Verifiable-Reward Post-Training Engine."""

__version__ = "1.0.0"

from vericount.dataset import ALL_WORDS, SYSTEM_PROMPT, build_word_counting_records
from vericount.rewards import (
    numbering_reward_func,
    spelling_reward_func,
    counting_reward_func,
    format_reward_func,
    correct_answer_reward_func,
    score_completion,
)
from vericount.trainer import GRPOConfigSpec, LoRASpec, build_training_spec
from vericount.telemetry import summarize_training_csv

__all__ = [
    "__version__",
    "ALL_WORDS",
    "SYSTEM_PROMPT",
    "build_word_counting_records",
    "numbering_reward_func",
    "spelling_reward_func",
    "counting_reward_func",
    "format_reward_func",
    "correct_answer_reward_func",
    "score_completion",
    "GRPOConfigSpec",
    "LoRASpec",
    "build_training_spec",
    "summarize_training_csv",
]
