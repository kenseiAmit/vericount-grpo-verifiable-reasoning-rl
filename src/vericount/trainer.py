"""4-bit QLoRA + vLLM + TRL GRPO training specification."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class LoRASpec:
    """Unsloth 4-bit QLoRA adapter specification across all 7 linear projections."""
    base_model: str = "unsloth/qwen2.5-3b-instruct-unsloth-bnb-4bit"
    r: int = 64
    lora_alpha: int = 64
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    max_seq_length: int = 512
    gpu_memory_utilization: float = 0.5


@dataclass(frozen=True)
class GRPOConfigSpec:
    """TRL GRPOTrainer hyperparameters for the 125-step Plan B convergence run."""
    learning_rate: float = 1.5e-5
    beta: float = 0.0001
    per_device_train_batch_size: int = 16
    num_generations: int = 4
    gradient_accumulation_steps: int = 2
    adam_beta1: float = 0.9
    adam_beta2: float = 0.99
    weight_decay: float = 0.1
    warmup_ratio: float = 0.1
    lr_scheduler_type: str = "cosine"
    optim: str = "adamw_8bit"
    max_prompt_length: int = 256
    max_completion_length: int = 200
    max_steps: int = 125
    use_vllm: bool = True


def build_training_spec() -> Dict[str, Any]:
    """Return serialized LoRA + GRPO configuration dictionaries."""
    return {"lora": asdict(LoRASpec()), "grpo": asdict(GRPOConfigSpec())}
