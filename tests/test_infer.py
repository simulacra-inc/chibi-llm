import jinja2
import pytest
import torch

from chibi_llm import config as cfg
from chibi_llm import infer
from conftest import LLM_JP_TEMPLATE


def conversation(exchanges, last_user=True):
    messages = []
    for k in range(exchanges):
        messages += [{"role": "user", "content": f"発話{k}"}, {"role": "assistant", "content": f"返事{k}"}]
    return messages + ([{"role": "user", "content": "最後の発話"}] if last_user else [])


@pytest.mark.parametrize("exchanges,last_user", [(0, True), (1, False), (2, True), (5, True)])
def test_the_prompt_is_llm_jps_chat_template_with_the_card_first(exchanges, last_user):
    messages = conversation(exchanges, last_user)
    card = "名前はミオ、年齢は十九歳。"
    with_card = [{"role": "system", "content": ""}] + [dict(m) for m in messages]
    with_card[1]["content"] = f"キャラクター：{card}\n\n相手の発話：{with_card[1]['content']}"
    expected = jinja2.Template(LLM_JP_TEMPLATE).render(messages=with_card, add_generation_prompt=last_user,
                                                       bos_token="<s>", eos_token="</s>")
    text, spans = infer.render(cfg.CHAT, card, messages, generation=last_user)
    assert text == expected
    assert [text[a:b] for a, b in spans] == [m["content"] + "</s>" for m in messages if m["role"] == "assistant"]


def test_the_prompt_keeps_the_last_four_exchanges_with_the_card_in_the_first(checkpoint):
    chibi = infer.load(checkpoint)
    text = infer.prompt(chibi, "名前はミオ。", conversation(6))
    assert "発話2" not in text and "返事2" not in text
    assert "キャラクター：名前はミオ。\n\n相手の発話：発話3" in text
    assert text.endswith("最後の発話\n\n### 応答:\n")
    with pytest.raises(ValueError):
        infer.prompt(chibi, "名前はミオ。", conversation(2, last_user=False))


def test_greedy_generation_follows_the_logits_and_stops_at_the_end_token(checkpoint):
    chibi = infer.load(checkpoint)
    eos = chibi.config.network["eos_token_id"]
    ids = infer.encode(chibi, infer.prompt(chibi, "名前はミオ。", conversation(1)))
    # Make the end token likely after a few steps, so that stopping is exercised.
    with torch.no_grad():
        chibi.model.lm_head.weight[eos] = chibi.model.lm_head.weight[eos] * 0.0 + chibi.model.model.norm.weight * 0.3
    expected, x = [], list(ids)
    for _ in range(chibi.config.sampling["max_new_tokens"]):
        token = int(infer.logits(chibi, x)[-1].argmax())
        if token == eos:
            break
        expected.append(token)
        x.append(token)
    assert infer.generate(chibi, ids) == expected


def test_sampling_is_the_same_for_a_seed(checkpoint):
    chibi = infer.load(checkpoint)
    ids = infer.encode(chibi, infer.prompt(chibi, "名前はミオ。", conversation(0)))
    assert infer.generate(chibi, ids, seed=7) == infer.generate(chibi, ids, seed=7)
