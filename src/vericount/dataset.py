"""Deterministic character-counting RLVR prompt dataset builder."""

from __future__ import annotations

import random
from typing import Dict, List

SYSTEM_PROMPT = """
Respond in the following format:
<reasoning>
Counting the number of [letter_to_count]'s in the word [word]
1. [first letter] - [count of requested letter so far] so far
2. [second letter] - [count of requested letter so far] so far
...
</reasoning>
<answer>
[number]
</answer>
"""

ALL_WORDS: List[str] = [
    "idea", "glow", "rust", "maze", "echo", "wisp", "veto", "lush", "gaze", "knit",
    "fume", "plow", "void", "oath", "grim", "crisp", "lunar", "fable", "quest", "verge",
    "brawn", "elude", "aisle", "ember", "crave", "ivory", "mirth", "knack", "wryly", "onset",
    "mosaic", "velvet", "sphinx", "radius", "summit", "banner", "cipher", "glisten", "mantle", "scarab",
    "expose", "fathom", "tavern", "fusion", "relish", "lantern", "enchant", "torrent", "capture", "orchard",
    "eclipse", "frescos", "triumph", "absolve", "gossipy", "prelude", "whistle", "resolve", "zealous", "mirage",
    "aperture", "sapphire",
]


def build_word_counting_records(words: List[str] | None = None) -> List[Dict[str, object]]:
    """Generate deterministic positive and zero-count character-reasoning records."""
    target_words = words if words is not None else ALL_WORDS
    records: List[Dict[str, object]] = []
    alphabet = list("abcdefghijklmnopqrstuvwxyz")
    for word in target_words:
        for letter in sorted(set(word)):
            records.append({"words": word, "letters": letter, "counts": word.count(letter)})
        negatives_left = int(len(word) // 7 + 1)
        rng = random.Random(word)
        shuffled = list(alphabet)
        rng.shuffle(shuffled)
        for letter in shuffled:
            if letter not in word:
                records.append({"words": word, "letters": letter, "counts": 0})
                negatives_left -= 1
            if negatives_left == 0:
                break
    return records


def format_chat_prompt(word: str, letter: str) -> List[Dict[str, str]]:
    """Format system and user messages for GRPO rollout generation."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f'How many of the letter "{letter}" are there in the word "{word}"'},
    ]
