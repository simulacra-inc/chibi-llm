import json

import pytest
import torch
from safetensors.torch import save_file

from chibi_llm import config as cfg
from chibi_llm import infer


def test_a_written_checkpoint_reads_back_the_same(checkpoint):
    config = cfg.read(checkpoint)
    model = infer.load(checkpoint).model
    for name, value in cfg.read_state(checkpoint).items():
        assert torch.equal(model.state_dict()[name], value)
    assert config.network["eos_token_id"] == 2


@pytest.mark.parametrize("change", [
    lambda c: c["sampling"].pop("top_k"),
    lambda c: c["chat"].pop("turns"),
    lambda c: c["network"].pop("rope_theta"),
    lambda c: c.pop("data"),
    lambda c: c.update(extra=1),
    lambda c: c.update(format=cfg.FORMAT + 1),
])
def test_a_config_missing_or_adding_a_key_is_refused(checkpoint, change):
    raw = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    change(raw)
    (checkpoint / "config.json").write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError):
        cfg.read(checkpoint)


def test_parameters_not_in_float32_are_refused(checkpoint):
    state = cfg.read_state(checkpoint)
    save_file({k: v.to(torch.bfloat16) for k, v in state.items()}, checkpoint / "model.safetensors")
    with pytest.raises(ValueError):
        cfg.read_state(checkpoint)
