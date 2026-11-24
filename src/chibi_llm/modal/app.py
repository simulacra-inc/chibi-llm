"""Training on Modal, run from the repository's root:

    modal run src/chibi_llm/modal/app.py --name llmjp150m-n0

The first run fetches the base model and imports it as a checkpoint into the Volume chibi-llm. The new
checkpoint is written to the Volume's runs/<name>/, and train.log comes back. data/train.jsonl and
data/eval-fixed.jsonl go into the image."""
import os
from pathlib import Path

import modal

BASE = "llm-jp/llm-jp-3-150m-instruct3"
REVISION = "5be263e1a3613cd5c163f41ad828c8de6a2aa6ec"   # 2025-02-04
app = modal.App("chibi-llm")
volume = modal.Volume.from_name("chibi-llm", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.10.0", "transformers==4.57.6", "tokenizers>=0.22,<0.23", "safetensors>=0.4",
                 "huggingface_hub==0.36.2")
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_file(Path("data/train.jsonl"), "/opt/data/train.jsonl")
    .add_local_file(Path("data/eval-fixed.jsonl"), "/opt/data/eval.jsonl")
    .add_local_python_source("chibi_llm")
)


@app.function(image=image, gpu=os.environ.get("GPU", "L40S"), cpu=4, memory=32768, timeout=8 * 3600,
              volumes={"/vol": volume})
def run(name: str, source: dict, epochs: int, batch: int, lr: float) -> str:
    from huggingface_hub import snapshot_download

    from chibi_llm.huggingface import import_base
    from chibi_llm.train import train

    base = Path("/vol/bases/llm-jp-3-150m-instruct3")
    if not (base / "config.json").exists():
        hf = Path("/tmp/hf")
        snapshot_download(BASE, revision=REVISION, local_dir=hf, allow_patterns=["*.json", "*.safetensors"])
        print(import_base(hf, base, "llm-jp-3-150m-instruct3", "2025-02-04", source, f"https://huggingface.co/{BASE}",
                          REVISION, "cuda"))
        volume.commit()
    out = Path("/vol/runs") / name
    if out.exists():
        raise FileExistsError(f"runs/{name} is already on the Volume")
    train(base, "/opt/data/train.jsonl", "/opt/data/eval.jsonl", out, name, source, epochs, batch, lr, device="cuda")
    volume.commit()
    return (out / "train.log").read_text()


@app.local_entrypoint()
def main(name: str, epochs: int = 2, batch: int = 32, lr: float = 2e-5):
    from chibi_llm.config import source

    print(run.remote(name, source(), epochs, batch, lr))
    print(f"to fetch it: modal volume get chibi-llm runs/{name} runs/{name}")
