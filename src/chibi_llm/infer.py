"""A conversation to a reply, stage by stage: the recent turns, the prompt with the character card, its tokens, the
logits, the generated tokens and their text. transformers' Llama is the network and its generate the sampling."""
from dataclasses import dataclass
from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import GenerationConfig, LlamaConfig, LlamaForCausalLM

from . import config as cfg


@dataclass
class Chibi:
    config: cfg.Config
    tokenizer: Tokenizer
    model: LlamaForCausalLM

    @property
    def device(self):
        return self.model.device


def network(config: cfg.Config, attention="eager") -> LlamaForCausalLM:
    # The reference runs eager attention, the plain arithmetic a runtime copies. sdpa, which training and the research
    # used, gave logits up to 8.7e-5 apart on llmjp150m-n0 in float32 on the Mac's CPU, and the same replies (2026-11-23).
    llama = LlamaConfig(**config.network, rope_scaling=None, attention_dropout=0.0, pretraining_tp=1,
                        attn_implementation=attention)
    return LlamaForCausalLM(llama).float()


def load(folder, device="cpu") -> Chibi:
    folder = Path(folder)
    config = cfg.read(folder)
    model = network(config)
    model.load_state_dict(cfg.read_state(folder), strict=True)
    tokenizer = Tokenizer.from_file(str(folder / config.tokenizer))
    return Chibi(config, tokenizer, model.to(device).eval())


def render(chat: dict, card: str, messages: list, generation: bool):
    """The prompt text, and the character spans of the assistant's replies with their end mark, which training learns.
    messages alternate user and assistant, starting with the user; the card goes into the first user turn."""
    text, spans = chat["head"], []
    for k, m in enumerate(messages):
        role = "user" if k % 2 == 0 else "assistant"
        if m["role"] != role:
            raise ValueError(f"message {k} is {m['role']}, expected {role}")
        if role == "user":
            text += chat["user"] + (chat["first_user"].format(card=card, text=m["content"]) if k == 0 else m["content"])
        else:
            text += chat["assistant"]
            start = len(text)
            text += m["content"] + chat["end"]
            spans.append((start, len(text)))
    if generation:
        text += chat["assistant"]
    return text, spans


def recent(chat: dict, messages: list) -> list:
    """The last chat["turns"] exchanges, ending with the user's new utterance."""
    if len(messages) % 2 == 0:
        raise ValueError("the conversation must end with the user's utterance")
    return messages[-(2 * chat["turns"] - 1):]


def prompt(chibi: Chibi, card: str, messages: list) -> str:
    return render(chibi.config.chat, card, recent(chibi.config.chat, messages), generation=True)[0]


def encode(chibi: Chibi, text: str) -> list:
    return chibi.tokenizer.encode(text, add_special_tokens=False).ids


@torch.no_grad()
def logits(chibi: Chibi, ids: list) -> torch.Tensor:
    return chibi.model(input_ids=torch.tensor([ids], device=chibi.device)).logits[0].float()


@torch.no_grad()
def generate(chibi: Chibi, ids: list, seed=None) -> list:
    """The new tokens up to the end token, without it: sampled with the config's settings from the seed, or greedy
    without a seed."""
    s, net = chibi.config.sampling, chibi.config.network
    eos = net["eos_token_id"]
    common = dict(max_new_tokens=s["max_new_tokens"], bos_token_id=net["bos_token_id"], eos_token_id=eos,
                  pad_token_id=eos)
    if seed is None:
        settings = GenerationConfig(do_sample=False, **common)
    else:
        torch.manual_seed(seed)
        settings = GenerationConfig(do_sample=True, temperature=s["temperature"], top_k=s["top_k"], top_p=s["top_p"],
                                    repetition_penalty=s["repetition_penalty"], **common)
    x = torch.tensor([ids], device=chibi.device)
    out = chibi.model.generate(x, attention_mask=torch.ones_like(x), generation_config=settings)[0, len(ids):].tolist()
    return out[:out.index(eos)] if eos in out else out


def decode(chibi: Chibi, ids: list) -> str:
    return chibi.tokenizer.decode(ids, skip_special_tokens=True).strip()


def reply(chibi: Chibi, card: str, messages: list, seed=None) -> str:
    return decode(chibi, generate(chibi, encode(chibi, prompt(chibi, card, messages)), seed))
