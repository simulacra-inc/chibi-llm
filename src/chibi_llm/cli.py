"""The chibi-llm command: chatting, importing the base, training, evaluating and narrowing the vocabulary."""
import argparse
import json
import random
from pathlib import Path

import torch


def default_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def chat(a):
    from . import infer
    from .data import read_cards
    cards = read_cards()
    names = {k: v.split("、")[0].removeprefix("名前は") for k, v in cards.items()}
    chibi = infer.load(a.checkpoint, a.device)
    card, history = a.card, []
    seeds = random.Random(a.seed)
    print(f"{names[card]}（{card}）と話せます。/card C05 で替える、/cards で一覧、/reset で最初から、/quit で終わる。\n")
    while True:
        try:
            text = input("あなた：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text == "/quit":
            break
        if text == "/cards":
            print("  ".join(f"{k} {v}" for k, v in names.items()) + "\n")
            continue
        if text == "/reset" or text.startswith("/card "):
            if text.startswith("/card "):
                new = text.split()[1].upper()
                if new not in cards:
                    print("（そのキャラクターはいません。/cards で一覧を見られます）\n")
                    continue
                card = new
            history = []
            print(f"（{names[card]}（{card}）と、会話を最初からにしました）\n")
            continue
        if not text:
            continue
        history.append({"role": "user", "content": text})
        reply = infer.reply(chibi, cards[card], history, None if a.greedy else seeds.randrange(2**31))
        history.append({"role": "assistant", "content": reply})
        print(f"{names[card]}：{reply}\n", flush=True)


def import_base(a):
    from . import config, huggingface
    print(json.dumps(huggingface.import_base(a.folder, a.out, a.name, a.version, config.source(), a.repository,
                                             a.commit, a.device)))


def train(a):
    from . import config, train
    train.train(a.base, a.train, a.eval, a.out or Path("runs") / a.name, a.name, config.source(), a.epochs, a.batch,
                a.lr, device=a.device)


def evaluate(a):
    from . import evaluate
    result = evaluate.evaluate(a.checkpoint, a.eval, a.device)
    loss = result["loss"]
    print(f"{'':8}{'per token':>10}{'per char':>10}{'tokens':>8}")
    for key in ("C01", "others", "all", *[k for k in loss if k.startswith("C") and k != "C01"]):
        print(f"{key:8}{loss[key]['token']:10.4f}{loss[key]['char']:10.4f}{loss[key]['tokens']:8}")
    for r in result["replies"]:
        print(f"{r['card']} {r['user']} → {r['reply']}")
    if a.out:
        Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


def vocab(a):
    from . import config, vocab
    vocab.prune(a.checkpoint, a.out, a.chat, a.wiki, a.size, a.chat_keep, a.wiki_lines, config.source())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="chibi-llm")
    sub = ap.add_subparsers(required=True)

    p = sub.add_parser("chat", help="talk with a checkpoint as a character")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--card", default="C01", help="C01 to C40, or H1 and H2, which were never trained on")
    p.add_argument("--seed", type=int)
    p.add_argument("--greedy", action="store_true", help="take the likeliest token instead of sampling")
    p.add_argument("--device", default="cpu")
    p.set_defaults(run=chat)

    p = sub.add_parser("import-base", help="make the base checkpoint from a Hugging Face folder of the base model")
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/llm-jp-3-150m-instruct3"))
    p.add_argument("--name", default="llm-jp-3-150m-instruct3")
    p.add_argument("--version", required=True, help="the date of the base's revision")
    p.add_argument("--repository", required=True, help="where the folder was downloaded from")
    p.add_argument("--commit", required=True, help="the revision downloaded")
    p.add_argument("--device", default="cpu")
    p.set_defaults(run=import_base)

    p = sub.add_parser("train", help="fine-tune the base checkpoint on the conversations")
    p.add_argument("--base", type=Path, default=Path("runs/llm-jp-3-150m-instruct3"))
    p.add_argument("--name", required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    p.add_argument("--eval", type=Path, default=Path("data/eval-fixed.jsonl"))
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--device", default=default_device())
    p.set_defaults(run=train)

    p = sub.add_parser("evaluate", help="loss per character on the fixed conversations, and greedy replies")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--eval", type=Path, default=Path("data/eval-fixed.jsonl"))
    p.add_argument("--out", type=Path, help="write the results as JSON")
    p.add_argument("--device", default="cpu")
    p.set_defaults(run=evaluate)

    p = sub.add_parser("vocab", help="narrow a checkpoint's vocabulary")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wiki", type=Path, required=True, help="gzipped jsonl of {\"text\": sentence}")
    p.add_argument("--chat", type=Path, default=Path("data/train.jsonl"))
    p.add_argument("--size", type=int, default=16000)
    p.add_argument("--chat-keep", type=int, default=12000)
    p.add_argument("--wiki-lines", type=int, default=200_000)
    p.set_defaults(run=vocab)

    a = ap.parse_args(argv)
    a.run(a)


if __name__ == "__main__":
    main()
