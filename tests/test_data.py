from tokenizers import Tokenizer

from chibi_llm import config as cfg
from chibi_llm import data
from conftest import CONVERSATIONS


def test_only_the_replies_and_their_end_mark_are_learned(checkpoint):
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    for row in CONVERSATIONS:
        ids, labels = data.example(tokenizer, cfg.CHAT, row)
        learned = [t for t in labels if t != -100]
        replies = "".join(m["content"] + "</s>" for m in row["messages"] if m["role"] == "assistant")
        assert tokenizer.decode(learned, skip_special_tokens=False) == replies
        assert len(labels) == len(ids)


def test_every_character_in_the_profiles_becomes_a_card():
    cards = data.read_cards()
    assert list(cards) == [f"C{i:02d}" for i in range(1, 41)] + ["H1", "H2"]
    assert all(card.startswith("名前は") and card.endswith("。") for card in cards.values())
