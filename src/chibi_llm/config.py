"""A checkpoint folder: config.json with every constant, model.safetensors in float32 under transformers' Llama names,
and the Hugging Face tokenizers file that config.json names."""
import json
import subprocess
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

FORMAT = 2
MODEL = "chibi-llm"
REPOSITORY = "https://github.com/simulacra-inc/chibi-llm"

# The fields of transformers' LlamaConfig that a checkpoint sets. This format fixes the rest: no rope scaling, no
# attention dropout, pretraining_tp 1.
NETWORK = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
           "num_key_value_heads", "head_dim", "hidden_act", "max_position_embeddings", "rms_norm_eps", "rope_theta",
           "attention_bias", "mlp_bias", "tie_word_embeddings", "bos_token_id", "eos_token_id")

# llm-jp-3-instruct3's chat template, which writes its preface only when a system turn is present and drops the
# system turn's text, so the card goes before the first utterance instead.
CHAT = {
    "head": "<s>以下は、タスクを説明する指示です。要求を適切に満たす応答を書きなさい。",
    "user": "\n\n### 指示:\n",
    "assistant": "\n\n### 応答:\n",
    "end": "</s>",
    "first_user": "キャラクター：{card}\n\n相手の発話：{text}",
    "turns": 4,
}
# top_k 50 is transformers' default, which applied when the research sampled replies without setting it.
SAMPLING = {"temperature": 0.7, "top_k": 50, "top_p": 0.9, "repetition_penalty": 1.1, "max_new_tokens": 64}

CREDITS = {
    "base": "llm-jp/llm-jp-3-150m-instruct3 by the LLM-jp project (Apache-2.0), the base model, and the data it was "
            "trained on: https://huggingface.co/llm-jp/llm-jp-3-150m-instruct3",
    "conversations": "Synthetic Japanese conversations of 40 characters that an LLM wrote for this model, which "
                     "taught it to reply as a character",
    "wikipedia": "Token counts over 200,000 sentences of the Japanese Wikipedia (wikimedia/wikipedia 20231101.ja, "
                 "CC BY-SA 4.0), which chose part of the vocabulary",
}

@dataclass(frozen=True)
class Config:
    format: int
    model: str
    name: str
    version: str
    license: str
    source: dict
    data: list
    tokenizer: str
    network: dict
    chat: dict
    sampling: dict


def _exact(got, want, where):
    missing, extra = set(want) - set(got), set(got) - set(want)
    if missing or extra:
        raise ValueError(f"{where}: missing {sorted(missing)}, unknown {sorted(extra)}")


def read(folder) -> Config:
    raw = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))
    _exact(raw, [f.name for f in fields(Config)], "config.json")
    if raw["format"] != FORMAT or raw["model"] != MODEL:
        raise ValueError(f"{folder}: {raw['model']} format {raw['format']}; this package reads {MODEL} format {FORMAT}")
    _exact(raw["network"], NETWORK, "config.json network")
    _exact(raw["chat"], CHAT, "config.json chat")
    _exact(raw["sampling"], SAMPLING, "config.json sampling")
    return Config(**raw)


def read_state(folder) -> dict:
    state = load_file(Path(folder) / "model.safetensors")
    other = sorted(k for k, v in state.items() if v.dtype != torch.float32)
    if other:
        raise ValueError(f"{folder}: parameters not in float32: {other[:3]}")
    return state


def write(folder, config: Config, state: dict, tokenizer: str):
    """tokenizer is the text of the Hugging Face tokenizers file."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().to("cpu", torch.float32).contiguous() for k, v in state.items()},
              folder / "model.safetensors", metadata={"format": "pt"})
    (folder / config.tokenizer).write_text(tokenizer, encoding="utf-8")
    (folder / "config.json").write_text(json.dumps(asdict(config), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def source() -> dict:
    """This repository and the commit of the code running now, +dirty when the working tree has changes."""
    root = Path(__file__).resolve().parents[2]
    git = ["git", "-C", str(root)]
    commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run([*git, "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip()
    return {"repository": REPOSITORY, "commit": commit + ("+dirty" if dirty else "")}

