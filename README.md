<div align="center">

<img src="assets/hero-banner.svg" alt="VeriCount Hero Banner" width="100%" />

<p>
  <a href="https://github.com/kenseiAmit/vericount-grpo-verifiable-reasoning-rl/actions/workflows/ci.yml">
    <img src="https://github.com/kenseiAmit/vericount-grpo-verifiable-reasoning-rl/actions/workflows/ci.yml/badge.svg" alt="CI Status" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/RLVR-TRL%20GRPO%20%2B%20vLLM-EC4899" alt="TRL GRPO" />
  <img src="https://img.shields.io/badge/License-MIT-10B981" alt="MIT License" />
</p>

</div>

## Architecture Blueprint

![VeriCount Architecture Blueprint](docs/images/architecture_blueprint.png)

## Overview

**VeriCount** applies **Reinforcement Learning with Verifiable Rewards (GRPO)** on `Qwen2.5-3B-Instruct` using `Unsloth` 4-bit QLoRA (`r=64, alpha=64`), `vLLM` PagedAttention rollouts, and **five deterministic regex & multiset reward functions** to eliminate sub-word tokenization hallucinations in character-level reasoning—without training a separate reward model.
