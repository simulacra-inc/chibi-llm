"""The conversations as training and evaluation read them: the rows of train.jsonl and eval.jsonl, the character cards,
and a conversation's token ids with labels on the replies. The conversations are synthetic data that an LLM wrote."""
import json
import re
from pathlib import Path

from tokenizers import Tokenizer

from .infer import render

CHARACTERS = Path(__file__).resolve().parent / "characters.md"


def read_rows(path) -> list:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def read_cards(path=CHARACTERS) -> dict:
    """Profiles to cards: {"C01": "名前はミオ、年齢は十九歳、…。"}."""
    cards = {}
    for block in re.split(r"^### ", Path(path).read_text(encoding="utf-8"), flags=re.M)[1:]:
        head, *rows = block.strip().splitlines()
        fields = dict(r.lstrip("- ").split("：", 1) for r in rows if "：" in r)
        cards[head.strip()] = "、".join(f"{k}は{v}" for k, v in fields.items()) + "。"
    return cards


def example(tokenizer: Tokenizer, chat: dict, row: dict):
    """A conversation's token ids, and labels that are the ids inside the replies and -100 elsewhere."""
    text, spans = render(chat, row["card"], row["messages"], generation=False)
    enc = tokenizer.encode(text, add_special_tokens=False)
    labels = [i if any(a <= start < b for a, b in spans) else -100 for i, (start, _) in zip(enc.ids, enc.offsets)]
    return enc.ids, labels
