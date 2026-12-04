from vericount.dataset import ALL_WORDS, build_word_counting_records, format_chat_prompt


def test_build_word_counting_records_deterministic():
    r1 = build_word_counting_records(["idea", "sapphire"])
    r2 = build_word_counting_records(["idea", "sapphire"])
    assert r1 == r2
    assert any(r["words"] == "sapphire" and r["letters"] == "p" and r["counts"] == 2 for r in r1)
    assert any(r["words"] == "idea" and r["counts"] == 0 for r in r1)


def test_full_corpus_size_and_prompt():
    assert len(ALL_WORDS) == 62
    records = build_word_counting_records()
    assert len(records) > 350
    msgs = format_chat_prompt("sapphire", "p")
    assert msgs[0]["role"] == "system"
    assert '"p"' in msgs[1]["content"] and '"sapphire"' in msgs[1]["content"]
