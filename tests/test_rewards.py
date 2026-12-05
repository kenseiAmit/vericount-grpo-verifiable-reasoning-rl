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
    scores = score_completion("sapphire", "p", GOOD_SAPPHIRE)
    assert scores["numbering"] == 0.5
    assert scores["spelling"] == 2.0
    assert scores["counting"] == 1.0
    assert scores["format"] == 1.0
    assert scores["correct_answer"] == 2.0
    assert scores["total"] == 6.5


def test_anti_bracket_specification_gaming_penalty():
    gamed = "<reasoning>\n1. i - [count] so far\n</reasoning>\n<answer>1</answer>"
    clean = "<reasoning>\n1. i - 1 so far\n</reasoning>\n<answer>1</answer>"
    r_gamed, r_clean = format_reward_func([[{"content": gamed}], [{"content": clean}]])
    assert r_clean - r_gamed == 0.5


def test_spelling_partial_credit_and_multiset_penalties():
    r_extra = spelling_reward_func([[{"content": "\n1. g - 0\n2. o - 0\n3. a - 1\n4. l - 1\n5. l - 1"}]], ["goal"])[0]
    r_exact = spelling_reward_func([[{"content": "\n1. g - 0\n2. o - 0\n3. a - 1\n4. l - 1"}]], ["goal"])[0]
    assert r_exact > r_extra


def test_counting_and_numbering_penalties():
    bad = "<reasoning>\n1. g - 9 so far\n1. x - 9 so far\n</reasoning>"
    assert counting_reward_func([[{"content": bad}]], ["g"])[0] < 0
    assert numbering_reward_func([[{"content": bad}]], ["g"])[0] < 0
