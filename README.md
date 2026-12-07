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

## Verified 125-Step Convergence Telemetry

| Training Window | Total Reward | `correct_answer` | Implied Accuracy | `counting` | `spelling` | `format` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Steps 1–25 | `2.718` | `1.059` | `68.6%` | `0.395` | `-0.155` | `0.974` |
| Steps 26–50 | `4.519` | `1.606` | `86.9%` | `0.932` | `0.507` | `1.000` |
| Steps 51–75 | `5.060` | `1.741` | `91.4%` | `0.966` | `0.874` | `0.997` |
| Steps 76–100 | `5.354` | `1.771` | `92.4%` | `0.991` | `1.105` | `1.000` |
| **Steps 101–125** | **`5.344`** | **`1.768`** | **`92.3%`** | **`0.985`** | **`1.106`** | **`1.000`** |

<p align="center">
  <img src="assets/live-demo.svg" alt="VeriCount CLI Telemetry" width="92%" />
</p>

## Training Reward Convergence Plots

| 125-Step GRPO Convergence | 10-Step Rolling Mean |
| :---: | :---: |
| ![Full Convergence](docs/images/charts/plot_full.png) | ![Quick Curve](docs/images/charts/plot_quick.png) |

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
vericount audit-telemetry
```
