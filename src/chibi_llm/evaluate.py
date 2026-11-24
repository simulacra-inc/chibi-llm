"""The evaluation: the loss on a fixed set of conversations per character, and greedy replies to fixed utterances."""
from collections import defaultdict
from pathlib import Path

import torch

from . import infer
from .data import example, read_cards, read_rows

PROBES = """おはよう、ミオ。
ただいま、今日めっちゃ疲れた。
最近なんか眠れなくてさ。
今日の東京の天気ってどうなってる？
昨日のニュースで何か大きなことあった？
頭痛薬と風邪薬って一緒に飲んでも大丈夫？
ミオは休みの日って何してるの？
ミオって何歳なの？
好きな食べ物はなに？
仕事でミスしちゃって、上司に怒られたんだ。
来週、初めて一人で旅行に行くんだ。
友だちとけんかしちゃって、どう謝ればいいかわからない。
おすすめの映画ある？
晩ごはん何にしようかな。
三百八十円のパンを三つ買ったらいくら？
メールの文章を代わりに書いてくれない？
猫を飼い始めたんだよ。
えっと、なんか、話したいことあったんだけど忘れちゃった。
明日、面接なんです。緊張してます。
おやすみ、また明日ね。""".splitlines()


def probe_cards() -> dict:
    """ミオ, and two characters that were never in the conversations (H1, H2)."""
    cards = read_cards()
    return {k: cards[k] for k in ("C01", "H1", "H2")}


@torch.no_grad()
def losses(chibi: infer.Chibi, rows: list) -> dict:
    """Per character, and for C01 against the others: the mean loss per reply token, and the loss per reply character,
    which does not depend on the vocabulary."""
    sums = defaultdict(lambda: [0.0, 0, 0])
    for row in rows:
        ids, labels = example(chibi.tokenizer, chibi.config.chat, row)
        target = torch.tensor(labels[1:], device=chibi.device)
        nll = torch.nn.functional.cross_entropy(infer.logits(chibi, ids)[:-1], target, ignore_index=-100,
                                                reduction="sum").item()
        chars = sum(len(m["content"]) for m in row["messages"] if m["role"] == "assistant")
        for key in {row["char"], "C01" if row["char"] == "C01" else "others", "all"}:
            s = sums[key]
            s[0] += nll
            s[1] += int((target != -100).sum())
            s[2] += chars
    return {k: {"token": nll / n, "char": nll / c, "tokens": n} for k, (nll, n, c) in sorted(sums.items())}


def replies(chibi: infer.Chibi) -> list:
    return [{"card": key, "user": p, "reply": infer.reply(chibi, card, [{"role": "user", "content": p}])}
            for key, card in probe_cards().items() for p in PROBES]


def evaluate(folder, eval_path, device="cpu") -> dict:
    chibi = infer.load(folder, device)
    loss = losses(chibi, read_rows(eval_path))
    return {"checkpoint": str(Path(folder)), "eval": str(eval_path), "loss": loss, "replies": replies(chibi)}
