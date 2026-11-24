# AGENTS.md

chibi-llm is a small chat model that talks as a character it is given, fine-tuned from llm-jp-3-150m-instruct3. It
trains the model and gives simulacra-inc/chibi-runtime checkpoints and the Python package that is the reference for what
the model computes; chibi-runtime converts the checkpoints to GGUF and runs them in the browser. Nothing of GGUF, wasm
or the browser belongs here.

## Layout

- `src/chibi_llm/`: `config.py` the checkpoint's settings and reading and writing a checkpoint folder; `infer.py`
  `load(folder)` and the computation from a conversation to a reply, stage by stage, which chibi-runtime dumps as its
  reference (the network is transformers' Llama, so there is no `model.py`); `data.py` the conversations (synthetic
  data an LLM wrote), the cards and the labels as `train.py` and `evaluate.py` read them, with the character profiles
  in `characters.md`; `train.py`, `evaluate.py`, `vocab.py` (narrows the vocabulary), `huggingface.py` (the only code
  that reads Hugging Face's form: it imports the base), `cli.py` (the `chibi-llm` command) and `modal/app.py`
  (training on Modal).
- `tests/`: shared fixtures in `conftest.py`, one `test_<module>.py` per module. Data and runs stay out of Git.
- `assets/`: the README's images. The figures are drawn by a script shared with the other chibi repositories,
  outside them.
- `huggingface/README.md`: the card of the Hugging Face repository.

## Checkpoints

- A checkpoint is a folder: `model.safetensors`, float32 under the names transformers' Llama gives, the tokenizer file
  that `config.json` names, and `config.json` with `format`, `model`, `name`, `version` (the date the weights were
  made), `license`, `source` (this repository and the commit, and `converted_from` for a converted one), `data` (the
  credits of the training data) and every constant the computation uses: the network, the chat format and the sampling
  settings. Nothing is filled in from a default.
- A change of a parameter's name or shape, or of a key's meaning, raises `format`.

## Code

- Comments are English, few, and say only what the code cannot: a quirk and the failure it causes, a measured value with
  its condition and date, a constraint, or why the simpler way was rejected.
- A file approaching 500 lines calls for a review of its responsibilities; split it along a coherent part.
- No fallback: fail loudly rather than degrade silently.
- A failing test points to a defect; no test fails on a deliberate change of wording, a name or a configured value.
- Training longer than about 15 minutes runs on Modal.

## Publishing

- The Hugging Face repository simulacra-inc/chibi-llm holds the released checkpoint at its top with
  `huggingface/README.md` as its card. chibi-runtime adds its GGUF files under `chibi-runtime/`; speech.cpp's files go to
  a repository of their own, simulacra-inc/chibi-llm-GGUF, since its catalog takes only GGUF files at a repository's top.
- A release is the version of `pyproject.toml`, tagged `v<version>` here and on Hugging Face when its files are uploaded:

  ```sh
  hf upload simulacra-inc/chibi-llm runs/llmjp150m-n0-v16k . \
    --include model.safetensors --include tokenizer.json --include config.json
  hf upload simulacra-inc/chibi-llm huggingface/README.md README.md
  hf repos tag create simulacra-inc/chibi-llm v0.1.0
  git tag v0.1.0 && git push origin v0.1.0
  ```

## Workflow

- `uv run pytest` before committing. Commit to main as the work goes, with one English sentence in the imperative and a
  body that says what and why.
- No docs/: this file and a short README.md are the documentation.
- The research models were converted once into `runs/`; the released checkpoint's `source` names this repository and
  the commit it was made at.
