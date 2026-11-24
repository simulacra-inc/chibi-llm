"""The only code that reads Hugging Face's form. The base, llm-jp-3-150m-instruct3 as published, becomes a checkpoint
once, and the checkpoint is checked against the folder as transformers runs it."""
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from . import config as cfg
from . import infer
from .data import read_cards
from .evaluate import PROBES

# Keys of a Hugging Face Llama config.json that do not change the computation, and those this format fixes.
IGNORED = {"architectures", "dtype", "torch_dtype", "transformers_version", "use_cache", "initializer_range",
           "_name_or_path"}
FIXED = {"model_type": "llama", "pretraining_tp": 1, "rope_scaling": None, "attention_dropout": 0.0}


def read(folder):
    """The network, float32 parameters and tokenizer text of a Hugging Face Llama folder."""
    folder = Path(folder)
    hf = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    for key, value in FIXED.items():
        if hf.get(key) != value:
            raise ValueError(f"{folder}: {key} is {hf.get(key)!r}, not {value!r}")
    unknown = set(hf) - set(cfg.NETWORK) - set(FIXED) - IGNORED
    if unknown:
        raise ValueError(f"{folder}: config keys this format does not know: {sorted(unknown)}")
    network = {k: hf[k] for k in cfg.NETWORK}
    network["rms_norm_eps"] = float(network["rms_norm_eps"])
    network["rope_theta"] = float(network["rope_theta"])
    state = {k: v.float() for k, v in load_file(folder / "model.safetensors").items()}
    return network, state, (folder / "tokenizer.json").read_text(encoding="utf-8")


def contexts() -> list:
    single = [[{"role": "user", "content": p}] for p in PROBES]
    longer = [{"role": "user", "content": "ただいま、今日めっちゃ疲れた。"},
              {"role": "assistant", "content": "おかえり。今日はゆっくり休もうね。"},
              {"role": "user", "content": "明日は晴れるかな？"},
              {"role": "assistant", "content": "天気予報は見ていないから、わからないな。"},
              {"role": "user", "content": "そっか。じゃあ寝る前に見ておくね。"}]
    return single + [longer]


@torch.no_grad()
def check(chibi: infer.Chibi, folder, seeds=(1000, 1001)) -> dict:
    """Runs the folder with AutoTokenizer, its chat template (an empty system turn, the card before the first
    utterance), AutoModelForCausalLM in float32 and generate with transformers' defaults, and counts the prompts,
    greedy replies and sampled replies that differ from the checkpoint's, with the largest difference of the logits."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(folder)
    hf_model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).to(chibi.device).eval()
    card = read_cards()["C01"]
    eos = chibi.config.network["eos_token_id"]
    s = chibi.config.sampling
    out = {"prompts": 0, "prompt_ids_differ": 0, "max_logit_diff": 0.0, "greedy_differ": 0, "sampled_differ": 0}
    for messages in contexts():
        hf_messages = [{"role": "system", "content": ""}, *[dict(m) for m in messages]]
        hf_messages[1]["content"] = f"キャラクター：{card}\n\n相手の発話：{hf_messages[1]['content']}"
        hf_text = hf_tok.apply_chat_template(hf_messages, tokenize=False, add_generation_prompt=True)
        hf_ids = hf_tok(hf_text, add_special_tokens=False)["input_ids"]
        out["prompts"] += 1
        out["prompt_ids_differ"] += infer.encode(chibi, infer.prompt(chibi, card, messages)) != hf_ids
        x = torch.tensor([hf_ids], device=chibi.device)
        diff = (hf_model(input_ids=x).logits[0].float() - infer.logits(chibi, hf_ids)).abs().max().item()
        out["max_logit_diff"] = max(out["max_logit_diff"], diff)

        def hf_generate(**settings):
            new = hf_model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=s["max_new_tokens"],
                                    eos_token_id=eos, pad_token_id=eos, **settings)[0, len(hf_ids):].tolist()
            return new[:new.index(eos)] if eos in new else new

        out["greedy_differ"] += hf_generate(do_sample=False) != infer.generate(chibi, hf_ids)
        for seed in seeds:
            torch.manual_seed(seed)
            theirs = hf_generate(do_sample=True, temperature=s["temperature"], top_p=s["top_p"],
                                 repetition_penalty=s["repetition_penalty"])
            out["sampled_differ"] += theirs != infer.generate(chibi, hf_ids, seed)
    return out


def import_base(folder, out, name, version, source, repository, commit, device="cpu") -> dict:
    """folder was downloaded from repository at commit; source is this repository's. Raises when the checkpoint
    does not compute what the folder computes."""
    folder = Path(folder)
    source = {**source, "converted_from": {
        "repository": repository, "commit": commit, "path": "model.safetensors",
        "sha256": hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()}}
    network, state, tokenizer = read(folder)
    config = cfg.Config(format=cfg.FORMAT, model=cfg.MODEL, name=name, version=version, license="Apache-2.0",
                        source=source, data=[cfg.CREDITS["base"]], tokenizer="tokenizer.json", network=network,
                        chat=dict(cfg.CHAT), sampling=dict(cfg.SAMPLING))
    cfg.write(out, config, state, tokenizer)
    result = check(infer.load(out, device), folder)
    if result["prompt_ids_differ"] or result["greedy_differ"] or result["sampled_differ"]:
        raise RuntimeError(f"{out} does not compute what {folder} computes: {result}")
    return result
