from vericount.rewards import (
    counting_reward_func,
    extract_letter_numbering,
    extract_spelling,
    extract_xml_answer,
    format_reward_func,
    numbering_reward_func,
    score_completion,
    spelling_reward_func,
)

GOOD_SAPPHIRE = """<reasoning>
Counting the number of p's in the word sapphire
1. s - 0 so far
2. a - 0 so far
3. p - 1 so far
4. p - 2 so far
5. h - 2 so far
6. i - 2 so far
7. r - 2 so far
8. e - 2 so far
</reasoning>
<answer>
2
</answer>"""


def test_extractors_and_perfect_score():
    assert extract_letter_numbering(GOOD_SAPPHIRE) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert extract_spelling(GOOD_SAPPHIRE) == "sapphire"
    assert extract_xml_answer(GOOD_SAPPHIRE) == "2"
