"""Narrows a checkpoint's vocabulary to the pieces it uses. llm-jp's tokenizer is a Unigram with byte fallback, so a
text whose pieces were removed is split again into the kept pieces and bytes, and every text can still be written.

The first 264 pieces (8 special, 256 bytes) and every one-character hiragana or katakana piece are kept; the rest are
the pieces most frequent in the conversations as training tokenizes them, up to chat_keep, then those most frequent
in Wikipedia sentences, up to size. Kept pieces keep their order and Unigram scores, and the embedding and output
rows of the kept pieces are taken out."""
import gzip
import itertools
import json
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch
from tokenizers import Tokenizer

from . import config as cfg
from .data import example, read_rows

FIXED = 264


def count_chat(tokenizer: Tokenizer, chat: dict, path) -> Counter:
    counts = Counter()
    for row in read_rows(path):
        counts.update(example(tokenizer, chat, row)[0])
    return counts


def count_wiki(tokenizer: Tokenizer, path, lines: int) -> Counter:
    counts = Counter()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in itertools.islice(f, lines):
            counts.update(tokenizer.encode(json.loads(line)["text"], add_special_tokens=False).ids)
    return counts


def prune(folder, out, chat_path, wiki_path, size=16000, chat_keep=12000, wiki_lines=200_000, source=""):
    """wiki_path is a gzipped jsonl of {"text": sentence}; the vocabulary of llmjp150m-n0-v16k came from the first
    200,000 lines of a split of the Japanese Wikipedia."""
    folder = Path(folder)
    config = cfg.read(folder)
    text = (folder / config.tokenizer).read_text(encoding="utf-8")
    tokenizer = Tokenizer.from_str(text)
    tj = json.loads(text)
    vocab = tj["model"]["vocab"]
    if tj["model"]["type"] != "Unigram" or not tj["model"].get("byte_fallback"):
        raise ValueError("the tokenizer is not a Unigram with byte fallback")
    if not all(p.startswith("<0x") for p, _ in vocab[8:FIXED]) or vocab[FIXED][0].startswith("<0x"):
        raise ValueError(f"the byte pieces are not ids 8 to {FIXED - 1}")

    chat, wiki = count_chat(tokenizer, config.chat, chat_path), count_wiki(tokenizer, wiki_path, wiki_lines)
    kana = {i for i, (p, _) in enumerate(vocab) if len(p.lstrip("▁")) == 1 and "ぁ" <= p.lstrip("▁") <= "ヿ"}
    keep = set(range(FIXED)) | kana
    for t, _ in chat.most_common():
        if len(keep) >= chat_keep:
            break
        keep.add(t)
    for t, _ in wiki.most_common():
        if len(keep) >= size:
            break
        keep.add(t)
    keep = sorted(keep)[:size]

    tj["model"]["vocab"] = [vocab[o] for o in keep]
    state = cfg.read_state(folder)
    index = torch.tensor(keep)
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        state[name] = state[name][index].contiguous()
    new = replace(config, name=f"{config.name}-v{size // 1000}k", version=time.strftime("%Y-%m-%d"), source=source,
                  data=[*config.data, cfg.CREDITS["wikipedia"]], network={**config.network, "vocab_size": len(keep)})
    cfg.write(out, new, state, json.dumps(tj, ensure_ascii=False))

    kept = set(keep)
    print(f"kept {len(keep)} of {len(vocab)} pieces ({len(kana)} kana); "
          f"parameters {sum(v.numel() for v in state.values()) / 1e6:.1f}M")
    print(f"chat token coverage {sum(v for t, v in chat.items() if t in kept) / sum(chat.values()):.4%}, "
          f"wiki token coverage {sum(v for t, v in wiki.items() if t in kept) / sum(wiki.values()):.4%}")
    return keep
