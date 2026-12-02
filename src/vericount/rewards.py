"""Five deterministic regex and multiset verifiable reward functions for GRPO."""

from __future__ import annotations

from collections import Counter
import re
from typing import Any, Dict, List, Tuple


def extract_letter_numbering(response: str) -> List[int]:
    """Extract leading step numbers from lines matching `N. <letter>`. """
    matches = re.findall(r"\n(\d+)\. [a-z]", response, flags=re.IGNORECASE)
    return [int(m) for m in matches] if matches else []


def extract_spelling(response: str) -> str:
    """Reconstruct the spelled sequence from `N. <letter>` lines."""
    matches = re.findall(r"\n\d+\. ([a-z])", response, flags=re.IGNORECASE)
    return "".join(matches) if matches else ""


def get_resp_letters_and_counts(response: str) -> List[Tuple[str, str]]:
    """Extract `(letter, running_count)` pairs from step-by-step reasoning lines."""
    matches = re.findall(r"\n(\d+)\. ([a-z])\D*(\d+)", response, flags=re.IGNORECASE)
    return [(letter, count) for _, letter, count in matches] if matches else []


def extract_xml_answer(text: str) -> str:
    """Extract trimmed content inside `<answer>...</answer>` tags."""
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    return match.group(1).strip() if match else ""


def numbering_reward_func(completions: List[List[Dict[str, Any]]], words: List[str], **kwargs: Any) -> List[float]:
    """Reward sequential `1..N` step numbering and penalize over-length lines."""
    responses = [c[0]["content"] for c in completions]
    rewards: List[float] = []
    for response, word in zip(responses, words):
        numbers = extract_letter_numbering(response)
        if not numbers:
            rewards.append(-0.5)
            continue
        score = 0.0
        for idx, spell_number in enumerate(numbers):
            line_number = idx + 1
            score += 0.5 if spell_number == line_number else -0.5
            if line_number > len(word):
                score -= 1.0
        rewards.append(score / max(1, len(word)))
    return rewards


def spelling_reward_func(completions: List[List[Dict[str, Any]]], words: List[str], **kwargs: Any) -> List[float]:
    """Reward exact spelling (+2.0) or dense positional alignment + multiset penalties."""
    responses = [c[0]["content"] for c in completions]
    rewards: List[float] = []
    for word, response in zip(words, responses):
        score = 0.0
        spelled = extract_spelling(response).lower()
        target = word.lower()
        if spelled == target:
            score += 2.0
        elif target:
            positional_matches = sum(a == b for a, b in zip(spelled, target))
            score += 1.0 * (positional_matches / len(target))
        score -= 0.5 * abs(len(spelled) - len(target))
        extra = sum((Counter(spelled) - Counter(target)).values())
        missing = sum((Counter(target) - Counter(spelled)).values())
        score -= 1.0 * extra
        score -= 0.5 * missing
        rewards.append(score)
    return rewards


def counting_reward_func(completions: List[List[Dict[str, Any]]], letters: List[str], **kwargs: Any) -> List[float]:
    """Verify cumulative target-letter count accuracy at every step."""
    responses = [c[0]["content"] for c in completions]
    rewards: List[float] = []
    for letter, response in zip(letters, responses):
        pairs = get_resp_letters_and_counts(response)
        if not pairs:
            rewards.append(-1.0)
            continue
        actual = 0
        score = 0.0
        for resp_letter, resp_count in pairs:
            if letter.lower() == resp_letter.lower():
                actual += 1
            score += 1.0 if int(resp_count) == actual else -1.0
        rewards.append(score / len(pairs))
    return rewards


def format_reward_func(completions: List[List[Dict[str, Any]]], **kwargs: Any) -> List[float]:
    """Enforce `<reasoning>...</reasoning><answer>...</answer>` XML and penalize literal `[brackets]`."""
    pattern = r"\s*<reasoning>.*?</reasoning>\s*<answer>.*?</answer>"
    rewards: List[float] = []
    for completion in completions:
        response = completion[0]["content"]
        score = 0.5 if re.match(pattern, response, flags=re.MULTILINE | re.DOTALL) else -0.5
        extracted = extract_xml_answer(response)
        if extracted.isascii() and extracted.isdigit():
            score += 0.5
        if "[" in response or "]" in response:
            score -= 0.5
        rewards.append(score)
    return rewards


def correct_answer_reward_func(
    prompts: List[List[Dict[str, str]]],
    completions: List[List[Dict[str, Any]]],
    counts: List[int],
    **kwargs: Any,
) -> List[float]:
    """Provide +2.0 terminal reward when extracted `<answer>` equals ground-truth count."""
    responses = [c[0]["content"] for c in completions]
    extracted = [extract_xml_answer(r) for r in responses]
    return [2.0 if str(r) == str(a) else -1.0 for r, a in zip(extracted, counts)]


def score_completion(word: str, letter: str, completion_text: str) -> Dict[str, float]:
    """Score a single completion across all 5 GRPO reward functions and return breakdown."""
    expected_count = word.lower().count(letter.lower())
    completions = [[{"content": completion_text}]]
    prompts = [[{"role": "user", "content": f'How many "{letter}" in "{word}"'}]]
    breakdown = {
        "numbering": numbering_reward_func(completions, [word])[0],
        "spelling": spelling_reward_func(completions, [word])[0],
        "counting": counting_reward_func(completions, [letter])[0],
        "format": format_reward_func(completions)[0],
        "correct_answer": correct_answer_reward_func(prompts, completions, [expected_count])[0],
    }
    breakdown["total"] = sum(breakdown.values())
    return breakdown
