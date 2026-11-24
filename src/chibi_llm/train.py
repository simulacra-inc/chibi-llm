"""Supervised fine-tuning on the conversations. Every weight learns; the loss covers only the assistant's replies and
their end mark. After each epoch the eval loss is measured, and the weights with the lowest one are written."""
import math
import random
import time
from dataclasses import replace
from pathlib import Path

import torch
from tokenizers import Tokenizer

from . import config as cfg
from .data import example, read_rows
from .infer import network


def batch(examples: list, pad: int, device):
    t = -(-max(len(i) for i, _ in examples) // 8) * 8
    x = torch.full((len(examples), t), pad, dtype=torch.long)
    y = torch.full((len(examples), t), -100, dtype=torch.long)
    mask = torch.zeros((len(examples), t), dtype=torch.long)
    for r, (ids, labels) in enumerate(examples):
        x[r, :len(ids)] = torch.tensor(ids)
        y[r, :len(labels)] = torch.tensor(labels)
        mask[r, :len(ids)] = 1
    return x.to(device), y.to(device), mask.to(device)


def train(base, train_path, eval_path, out, name, source, epochs=2, batch_size=32, lr=2e-5, warmup=20, seed=0,
          device="cuda"):
    """base is the checkpoint of llm-jp-3-150m-instruct3; out receives the new checkpoint and train.log."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(device)

    def log(message):
        print(message, flush=True)
        with open(out / "train.log", "a") as f:
            f.write(message + "\n")

    start_from = cfg.read(base)
    config = replace(start_from, name=name, source=source, data=[*start_from.data, cfg.CREDITS["conversations"]])
    tokenizer_text = (Path(base) / start_from.tokenizer).read_text(encoding="utf-8")
    model = network(config, attention="sdpa")
    model.load_state_dict(cfg.read_state(base), strict=True)
    model.to(device)
    tokenizer = Tokenizer.from_str(tokenizer_text)
    pad = config.network["eos_token_id"]
    train_set = [example(tokenizer, config.chat, r) for r in read_rows(train_path)]
    eval_set = [example(tokenizer, config.chat, r) for r in read_rows(eval_path)]
    log(f"base {base} ({sum(p.numel() for p in model.parameters()) / 1e6:.0f}M); train {len(train_set)} conversations "
        f"({sum(len(i) for i, _ in train_set):,} tokens, {sum(sum(t != -100 for t in y) for _, y in train_set):,} "
        f"reply tokens), eval {len(eval_set)}; lr {lr}, batch {batch_size}, epochs {epochs}, {device}")
    autocast = torch.autocast(device.type, dtype=torch.bfloat16)

    def eval_loss():
        model.eval()
        total = count = 0.0
        with torch.no_grad(), autocast:
            for s in range(0, len(eval_set), batch_size):
                x, y, mask = batch(eval_set[s:s + batch_size], pad, device)
                n = (y[:, 1:] != -100).sum().item()
                total += model(input_ids=x, attention_mask=mask, labels=y).loss.float().item() * n
                count += n
        model.train()
        return total / count

    steps = epochs * math.ceil(len(train_set) / batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s / steps, 1.0))))
    best, best_state, best_epoch = eval_loss(), None, 0
    log(f"epoch 0 eval loss {best:.4f}")
    start, seen = time.time(), 0
    for epoch in range(1, epochs + 1):
        order = list(range(len(train_set)))
        random.shuffle(order)
        total, batches = 0.0, 0
        for s in range(0, len(order), batch_size):
            x, y, mask = batch([train_set[i] for i in order[s:s + batch_size]], pad, device)
            with autocast:
                loss = model(input_ids=x, attention_mask=mask, labels=y).loss
            loss.float().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            total += loss.item()
            batches += 1
            seen += int(mask.sum())
            if device.type == "mps" and batches % 20 == 0:
                torch.mps.empty_cache()
        current = eval_loss()
        elapsed = time.time() - start
        log(f"epoch {epoch} train loss {total / batches:.4f} eval loss {current:.4f} "
            f"({elapsed:.0f}s, {seen / elapsed:,.0f} tokens/s)")
        if current < best:
            best, best_epoch = current, epoch
            best_state = {k: v.detach().to("cpu", torch.float32, copy=True) for k, v in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError(f"the eval loss never went below {best:.4f}; nothing written")
    config = replace(config, version=time.strftime("%Y-%m-%d"))
    cfg.write(out, config, best_state, tokenizer_text)
    log(f"wrote epoch {best_epoch} (eval loss {best:.4f}) to {out}")
    return out
