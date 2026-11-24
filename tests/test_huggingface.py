import hashlib
import json

import pytest
import torch

from chibi_llm import config as cfg
from chibi_llm import huggingface
from conftest import SOURCE


def test_the_base_becomes_a_checkpoint_that_computes_the_same_and_says_where_it_came_from(tmp_path, hf_base, checkpoint):
    out = tmp_path / "base"
    result = huggingface.import_base(hf_base, out, "tiny", "2026-11-23", SOURCE, "https://example.org/tiny", "abc")
    assert (result["prompt_ids_differ"], result["greedy_differ"], result["sampled_differ"]) == (0, 0, 0)
    assert result["max_logit_diff"] < 1e-4
    converted, original = cfg.read_state(out), cfg.read_state(checkpoint)
    assert all(torch.equal(converted[k], original[k].to(torch.bfloat16).float()) for k in original)
    origin = cfg.read(out).source["converted_from"]
    assert origin["sha256"] == hashlib.sha256((hf_base / "model.safetensors").read_bytes()).hexdigest()


def test_a_folder_with_rope_scaling_is_refused(hf_base):
    hf = json.loads((hf_base / "config.json").read_text())
    hf["rope_scaling"] = {"type": "linear", "factor": 2.0}
    (hf_base / "config.json").write_text(json.dumps(hf))
    with pytest.raises(ValueError):
        huggingface.read(hf_base)
