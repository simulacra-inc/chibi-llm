<p align="center"><img src="assets/banner.png" alt="chibi-llm" width="768"></p>

<p align="center">A small Japanese chat model that talks as the character it is given, small enough to run in the browser.</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> · <a href="#install">Install</a> · <a href="#quick-start">Quick start</a> · <a href="#training">Training</a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="assets/badges/license.svg"></a>
  <img alt="Parameters: 66.7M" src="assets/badges/parameters.svg">
  <img alt="Weights: 71.3 MB int8" src="assets/badges/weights.svg">
  <a href="https://github.com/simulacra-inc/chibi-runtime"><img alt="Runs in the browser with chibi-runtime" src="assets/badges/browser.svg"></a>
  <img alt="Python 3.11" src="assets/badges/python.svg">
</p>

The weights are at [simulacra-inc/chibi-llm](https://huggingface.co/simulacra-inc/chibi-llm) on Hugging Face.

## Benchmarks

We measured the loss on the replies of 289 conversations held out from training, in bits per character so that models
with different vocabularies can be compared, and the speed of the int8 model in Chrome on an Apple M5, on one thread.

<table><tr>
<td><img src="assets/benchmarks-quality.png" alt="Loss in bits per character of chibi-llm and its base model" width="420"></td>
<td><img src="assets/benchmarks-speed.png" alt="Time per token in the browser" width="420"></td>
</tr></table>

| Bits per character | All 40 characters | Mio (C01) | The other 39 |
|---|---|---|---|
| chibi-llm, 16k vocabulary | 1.67 | 1.65 | 1.68 |
| chibi-llm, full vocabulary | 1.67 | 1.65 | 1.68 |
| Base model, llm-jp-3-150m-instruct3 | 4.13 | 4.15 | 4.13 |

| In the browser | Relaxed SIMD | SIMD |
|---|---|---|
| Time per generated token | 16.1 ms | 16.3 ms |
| Time per prompt token | 1.16 ms | 1.87 ms |

The loss shows how closely a model follows conversations like the ones it learned from, not how good its replies are;
the base model, before fine-tuning, describes the character instead of speaking as it. The int8 file is 71.3 MB and
runs in 88.9 MB of WebAssembly memory. With the full vocabulary, generation took 37.8 ms per token, measured in
Node.js.

## Architecture

<p align="center"><img src="assets/architecture.png" alt="How chibi-llm turns a character card and a conversation into a reply" width="900"></p>

chibi-llm is llm-jp-3-150m-instruct3, a Llama network of 12 layers that are 512 wide, fine-tuned to answer as a
character. The character card and the last four exchanges are written in llm-jp's instruction format, and the reply
comes one token at a time. Narrowing the vocabulary from 99,584 to 16,000 tokens took the parameters from 152.3M to
66.7M, since the embedding and the output head hold one row for each token; a character whose tokens were dropped is
written as bytes.

## Requirements

- Python 3.11 or later and [uv](https://docs.astral.sh/uv/). Chatting runs on a CPU.
- Training needs the conversations, which are not public, a [Modal](https://modal.com) account (the `modal` extra) and,
  to narrow the vocabulary, sentences of Japanese Wikipedia.

## Install

```sh
git clone https://github.com/simulacra-inc/chibi-llm.git
cd chibi-llm
uv sync
```

## Quick start

A checkpoint is a folder with `model.safetensors`, `tokenizer.json` and `config.json`. A character card is one sentence
with the character's name, age, first-person pronoun, way of speaking and likes; the package holds the cards of the 40
training characters and of two that were never trained on (H1, H2). The released checkpoint is downloaded with the
[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli):

```sh
hf download simulacra-inc/chibi-llm model.safetensors config.json tokenizer.json --local-dir runs/llmjp150m-n0-v16k
```

```python
import chibi_llm
from chibi_llm.data import read_cards

chibi = chibi_llm.load("runs/llmjp150m-n0-v16k")
card = read_cards()["C01"]    # 名前はミオ、年齢は十九歳、一人称はわたし、口調はやわらかいくだけた口調…
messages = [{"role": "user", "content": "おはよう。"}]
print(chibi_llm.infer.reply(chibi, card, messages))           # おはよう。朝から元気だね。
print(chibi_llm.infer.reply(chibi, card, messages, seed=0))   # sampled with the settings in config.json
```

The reply answers the last utterance and sees the last four exchanges. Without a seed it is greedy; with one, it is
sampled at temperature 0.7, top-k 50 and top-p 0.9, after a repetition penalty of 1.1.

## Command line

```sh
uv run chibi-llm chat runs/llmjp150m-n0-v16k --card C01
```

In the chat, `/card C05` changes the character, `/cards` lists them, `/reset` starts over and `/quit` ends it.
`uv run chibi-llm --help` lists the other commands.

## Training

chibi-llm is fine-tuned on the replies of synthetic conversations of 40 characters that an LLM wrote. Each line of
`data/train.jsonl` and `data/eval-fixed.jsonl` is one conversation: the character's number (`char`), its card (`card`)
and the messages (`messages`). Training takes about 16 minutes on one L40S on Modal; it runs two epochs and keeps the
one with the lower loss on `data/eval-fixed.jsonl`. Narrowing the vocabulary keeps the tokens that the conversations
and 200,000 sentences of Japanese Wikipedia use most.

```sh
uv sync --extra modal
uv run modal run src/chibi_llm/modal/app.py --name llmjp150m-n0
uv run modal volume get chibi-llm runs/llmjp150m-n0 runs/llmjp150m-n0
uv run chibi-llm vocab runs/llmjp150m-n0 --out runs/llmjp150m-n0-v16k --wiki <Wikipedia sentences, .jsonl.gz>
uv run chibi-llm evaluate runs/llmjp150m-n0-v16k
```

To run a model you trained in the browser, convert what `chibi-llm vocab` writes and load it with
[chibi-runtime](https://github.com/simulacra-inc/chibi-runtime#your-own-model).

## Acknowledgements

- The base model is [llm-jp-3-150m-instruct3](https://huggingface.co/llm-jp/llm-jp-3-150m-instruct3) by the LLM-jp
  project (Apache-2.0).
- The vocabulary was chosen partly by counting tokens in 200,000 sentences of Japanese Wikipedia
  ([wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), 20231101.ja, CC BY-SA 4.0).
- The training conversations are synthetic data that an LLM wrote.

## License

The code and the weights are under the Apache License 2.0 ([LICENSE](LICENSE)).
