---
license: apache-2.0
language:
- ja
pipeline_tag: text-generation
library_name: chibi-llm
base_model: llm-jp/llm-jp-3-150m-instruct3
base_model_relation: finetune
tags:
- llama
- chat
- roleplay
- browser
datasets:
- wikimedia/wikipedia
---

# chibi-llm

A small Japanese chat model of 66.7M parameters that talks as the character it is given: from a character card and the
last four exchanges, it writes a reply. It is [llm-jp-3-150m-instruct3](https://huggingface.co/llm-jp/llm-jp-3-150m-instruct3)
fine-tuned to answer as a character, with its vocabulary narrowed from 99,584 to 16,000 tokens. The code, the training
and the full benchmarks are in [simulacra-inc/chibi-llm](https://github.com/simulacra-inc/chibi-llm).

## Files

| File | What it is |
|---|---|
| `model.safetensors`, `config.json` | The checkpoint, float32, for the `chibi_llm` Python package (266.9 MB) |
| `tokenizer.json` | The checkpoint's tokenizer, 16,000 tokens (0.5 MB) |
| `chibi-runtime/chibi-llm-int8.gguf` | For [chibi-runtime](https://github.com/simulacra-inc/chibi-runtime) in the browser, int8 weights (71.3 MB) |
| `chibi-runtime/chibi-llm-int4.gguf` | The same with int4 weights (42.1 MB) |

The GGUF files run only with chibi-runtime.

## Use

In Python, with the package of the GitHub repository:

```sh
pip install git+https://github.com/simulacra-inc/chibi-llm
hf download simulacra-inc/chibi-llm model.safetensors config.json tokenizer.json --local-dir chibi-llm
```

```python
import chibi_llm
from chibi_llm.data import read_cards

chibi = chibi_llm.load("chibi-llm")
card = read_cards()["C01"]    # 名前はミオ、年齢は十九歳、一人称はわたし、口調はやわらかいくだけた口調…
messages = [{"role": "user", "content": "おはよう。"}]
print(chibi_llm.infer.reply(chibi, card, messages))           # おはよう。朝から元気だね。
print(chibi_llm.infer.reply(chibi, card, messages, seed=0))   # sampled with the settings in config.json
```

A character card is one sentence with the character's name, age, first-person pronoun, way of speaking and likes; the
package holds the cards of the 40 training characters and of two that were never trained on (H1, H2). Without a seed
the reply is greedy; with one, it is sampled at temperature 0.7, top-k 50 and top-p 0.9, after a repetition penalty of
1.1.

In the browser, with the npm package [chibi-runtime](https://www.npmjs.com/package/chibi-runtime), which fetches the
int8 file from this repository and keeps it in the browser's cache:

```js
import { load } from "chibi-runtime/llm";

const chat = await load("chibi-llm");
const text = chat.reply(card, [{ role: "user", content: "ただいま、今日めっちゃ疲れた。" }]);   // card: the character
```

## Benchmarks

Loss on the replies of 289 conversations held out from training, in bits per character so that models with different
vocabularies can be compared. It shows how closely a model follows conversations like the ones it learned from, not how
good its replies are.

| Model | All 40 characters | Mio (C01) | The other 39 |
|---|---:|---:|---:|
| chibi-llm, 16k vocabulary | 1.67 | 1.65 | 1.68 |
| chibi-llm, full vocabulary | 1.67 | 1.65 | 1.68 |
| [llm-jp-3-150m-instruct3](https://huggingface.co/llm-jp/llm-jp-3-150m-instruct3), the base model | 4.13 | 4.15 | 4.13 |

In Chrome on an Apple M5, the int8 file takes 16.1 ms per generated token.

## Training data

- The base model, llm-jp-3-150m-instruct3 by the LLM-jp project (Apache-2.0), and the data it was trained on, which its
  card lists.
- Synthetic conversations of 40 characters that an LLM wrote, on whose replies the model was fine-tuned.
- Token counts over 200,000 sentences of Japanese Wikipedia
  ([wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), 20231101.ja, CC BY-SA 4.0), which chose
  part of the vocabulary.

## License

The weights and the code are under the Apache License 2.0. The weights are a modified version of
llm-jp-3-150m-instruct3 by the LLM-jp project, also under the Apache License 2.0: we fine-tuned it to answer as a
character and narrowed its vocabulary from 99,584 to 16,000 tokens, keeping the embedding and output rows of the kept
tokens.
