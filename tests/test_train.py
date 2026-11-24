import json

import torch

from chibi_llm import infer
from chibi_llm.evaluate import losses
from chibi_llm.train import train
from conftest import CONVERSATIONS, SOURCE


def test_training_lowers_the_loss_and_writes_a_checkpoint_that_loads(tmp_path, checkpoint):
    data = tmp_path / "conversations.jsonl"
    data.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in CONVERSATIONS * 4), encoding="utf-8")
    out = train(checkpoint, data, data, tmp_path / "run", "tiny-run", SOURCE, epochs=3, batch_size=4, lr=3e-3,
                warmup=1, device="cpu")
    base = infer.load(checkpoint)
    trained = infer.load(out)
    assert trained.config.network == base.config.network
    assert losses(trained, CONVERSATIONS)["all"]["token"] < losses(base, CONVERSATIONS)["all"]["token"]
    assert any(not torch.equal(a, b) for a, b in zip(trained.model.parameters(), base.model.parameters()))
