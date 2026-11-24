from chibi_llm import infer
from chibi_llm.evaluate import losses
from conftest import CONVERSATIONS


def test_each_reply_token_is_counted_once_in_c01_and_once_in_the_others(checkpoint):
    loss = losses(infer.load(checkpoint), CONVERSATIONS)
    assert loss["C01"]["tokens"] + loss["others"]["tokens"] == loss["all"]["tokens"]
    assert loss["others"]["tokens"] == sum(v["tokens"] for k, v in loss.items() if k.startswith("C") and k != "C01")
