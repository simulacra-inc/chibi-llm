import gzip
import json

import torch

from chibi_llm import infer
from chibi_llm.vocab import prune
from conftest import CONVERSATIONS, UNUSED


def test_a_narrowed_vocabulary_drops_unused_pieces_and_computes_the_same_on_what_it_kept(tmp_path, checkpoint):
    chat = tmp_path / "train.jsonl"
    chat.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in CONVERSATIONS), encoding="utf-8")
    wiki = tmp_path / "wiki.jsonl.gz"
    with gzip.open(wiki, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"text": "明日は晴れるかな？"}, ensure_ascii=False) + "\n")
    old = infer.load(checkpoint)
    keep = prune(checkpoint, tmp_path / "small", chat, wiki, size=1000, chat_keep=1000, wiki_lines=10)
    new = infer.load(tmp_path / "small")
    pieces = [old.tokenizer.id_to_token(i) for i in range(old.tokenizer.get_vocab_size())]
    assert sorted(set(pieces) - {new.tokenizer.id_to_token(i) for i in range(len(keep))}) == sorted(UNUSED)
    assert new.config.network["vocab_size"] == len(keep)

    for row in CONVERSATIONS:
        text = infer.render(old.config.chat, row["card"], row["messages"], generation=False)[0]
        old_ids, new_ids = infer.encode(old, text), infer.encode(new, text)
        assert [keep[i] for i in new_ids] == old_ids
        assert torch.allclose(infer.logits(new, new_ids), infer.logits(old, old_ids)[:, keep], atol=1e-5)

    text = "犬と猫と海、知らない文字😀も書ける"
    assert infer.decode(new, infer.encode(new, text)) == text
