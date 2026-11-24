import json

import pytest
import torch
from safetensors.torch import save_file

from chibi_llm import config as cfg
from chibi_llm.infer import network

SPECIAL = ["<unk>", "<s>", "</s>", "<MASK|LLM-jp>", "<PAD|LLM-jp>", "<CLS|LLM-jp>", "<SEP|LLM-jp>", "<EOD|LLM-jp>"]
TEXTS = [cfg.CHAT[k] for k in ("head", "user", "assistant")] + [cfg.CHAT["first_user"].format(card="", text=""),
    "名前はミオ、年齢は十九歳。", "ただいま、今日めっちゃ疲れた。", "おかえり。ゆっくり休もうね。", "明日は晴れるかな？",
    "天気予報は見ていないから、わからないな。", "うん。", "そっか、ありがとう！"]
CONVERSATIONS = [
    {"id": "S000001", "char": "C01", "card": "名前はミオ、年齢は十九歳。",
     "messages": [{"role": "user", "content": "ただいま、今日めっちゃ疲れた。"},
                  {"role": "assistant", "content": "おかえり。ゆっくり休もうね。"},
                  {"role": "user", "content": "明日は晴れるかな？"},
                  {"role": "assistant", "content": "天気予報は見ていないから、わからないな。"}]},
    {"id": "S000002", "char": "C02", "card": "名前はミオ、年齢は十九歳。",
     "messages": [{"role": "user", "content": "うん。"}, {"role": "assistant", "content": "そっか、ありがとう！"}]},
]


UNUSED = ("犬", "猫", "海")
SOURCE = {"repository": "test", "commit": "test"}
# llm-jp-3-150m-instruct3's chat template, which the model was trained with.
LLM_JP_TEMPLATE = (
    "{{bos_token}}{% for message in messages %}{% if message['role'] == 'user' %}{{ '\\n\\n### 指示:\\n' + "
    "message['content'] }}{% elif message['role'] == 'system' %}{{ '以下は、タスクを説明する指示です。要求を適切に満たす応答を"
    "書きなさい。' }}{% elif message['role'] == 'assistant' %}{{ '\\n\\n### 応答:\\n' + message['content'] + eos_token }}"
    "{% endif %}{% if loop.last and add_generation_prompt %}{{ '\\n\\n### 応答:\\n' }}{% endif %}{% endfor %}")



def tokenizer_text(extra=UNUSED) -> str:
    """A small llm-jp-like tokenizer: Unigram with byte fallback, the same special tokens, normalizer and decoder."""
    chars = sorted({c for t in TEXTS for c in t.replace("<s>", "").replace("</s>", "")} - {" "})
    vocab = [[s, 0.0] for s in SPECIAL] + [[f"<0x{b:02X}>", 0.0] for b in range(256)]
    vocab += [[p, -2.0] for p in extra] + [[c, -5.0] for c in chars] + [["▁", -3.0]]
    return json.dumps({
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [{"id": i, "content": s, "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": True} for i, s in enumerate(SPECIAL)],
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type": "Replace", "pattern": {"Regex": "(?<!\\n)^"}, "content": "▁"},
            {"type": "Replace", "pattern": {"Regex": " "}, "content": "▁"}]},
        "pre_tokenizer": None, "post_processor": None,
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "ByteFallback"}, {"type": "Replace", "pattern": {"Regex": "▁"}, "content": " "}, {"type": "Fuse"},
            {"type": "Replace", "pattern": {"Regex": "(?<!\\n)^ "}, "content": ""}]},
        "model": {"type": "Unigram", "unk_id": 0, "vocab": vocab, "byte_fallback": True},
    }, ensure_ascii=False)


def tiny_network(vocab_size) -> dict:
    return {"vocab_size": vocab_size, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 8, "hidden_act": "silu",
            "max_position_embeddings": 512, "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "attention_bias": False,
            "mlp_bias": False, "tie_word_embeddings": False, "bos_token_id": 1, "eos_token_id": 2}


def make_config(net, name="tiny") -> cfg.Config:
    return cfg.Config(format=cfg.FORMAT, model=cfg.MODEL, name=name, version="2026-11-23", license="Apache-2.0",
                      source=SOURCE, data=[], tokenizer="tokenizer.json", network=net, chat=dict(cfg.CHAT),
                      sampling=dict(cfg.SAMPLING))


@pytest.fixture
def checkpoint(tmp_path):
    text = tokenizer_text()
    config = make_config(tiny_network(len(json.loads(text)["model"]["vocab"]) + 4))
    torch.manual_seed(0)
    state = network(config).state_dict()
    folder = tmp_path / "tiny"
    cfg.write(folder, config, state, text)
    return folder


@pytest.fixture
def hf_base(tmp_path, checkpoint):
    """The tiny checkpoint as a Hugging Face folder in bfloat16, as the base model is published."""
    config = cfg.read(checkpoint)
    folder = tmp_path / "hf"
    folder.mkdir()
    hf = {**config.network, "model_type": "llama", "architectures": ["LlamaForCausalLM"], "pretraining_tp": 1,
          "rope_scaling": None, "attention_dropout": 0.0, "torch_dtype": "bfloat16", "use_cache": True}
    (folder / "config.json").write_text(json.dumps(hf))
    save_file({k: v.to(torch.bfloat16) for k, v in cfg.read_state(checkpoint).items()}, folder / "model.safetensors")
    (folder / "tokenizer.json").write_text((checkpoint / "tokenizer.json").read_text(encoding="utf-8"), encoding="utf-8")
    (folder / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>",
        "pad_token": "<PAD|LLM-jp>", "clean_up_tokenization_spaces": False, "chat_template": LLM_JP_TEMPLATE}))
    return folder
