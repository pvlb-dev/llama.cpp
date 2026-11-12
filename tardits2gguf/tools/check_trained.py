"""Numeric + sample check for a trained (BPE-tokenized) TARDITS checkpoint.

Loads the checkpoint with the Python reference, encodes a prompt with the same HF tokenizer
the model was trained on, computes the full-window forward logits for the last token, then
compares llama.cpp's KV-cached prefill against those logits via tardits_parity_ids.

    uv run python tools/check_trained.py --ckpt ../models/tardits/hyper_l2_smol.pt \
        --tokenizer-dir ../build/tokenizers/smollm2 --gguf ../models/tardits/hyper_l2_smol.gguf
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--prompt", default="The quick brown fox jumps over the lazy dog.")
    ap.add_argument("--work-dir", type=Path, default=ROOT / "build" / "trained-check")
    ap.add_argument("--cxx", default="g++")
    args = ap.parse_args()

    from tokenizers import Tokenizer
    from tardits.models.base import ModelConfig
    from tardits.models.hyper import HyperFormer
    from tardits.models.rat import RAT

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    sd = ck["model_state_dict"]
    from tardits2gguf.convert import infer_arch

    arch = infer_arch(sd)
    model = (RAT if arch == "rat" else HyperFormer)(cfg)
    model.load_state_dict(sd)
    model.eval()

    tok = Tokenizer.from_file(str(args.tokenizer_dir / "tokenizer.json"))
    ids = tok.encode(args.prompt, add_special_tokens=False).ids
    print(f"prompt ids ({len(ids)}): {ids[:16]}{'...' if len(ids) > 16 else ''}")

    with torch.no_grad():
        logits, _ = model(torch.tensor([ids]))
        gold = logits[0, -1].numpy().astype(np.float32)
        print(f"golden first5: {gold[:5].round(4)}  argmax {int(gold.argmax())}")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    ids_path = args.work_dir / "ids.bin"
    gold_path = args.work_dir / "golden.f32"
    np.asarray(ids, dtype=np.int32).tofile(ids_path)
    gold.tofile(gold_path)

    exe = args.work_dir / "tardits_parity_ids"
    cmd = [args.cxx, "-O2", "-std=c++17", f"-I{ROOT}/include", f"-I{ROOT}/ggml/include",
           str(ROOT / "tardits2gguf/tools/tardits_parity_ids.cpp"), "-o", str(exe),
           f"-L{ROOT}/build/bin", "-lllama", "-lggml", "-lggml-base",
           f"-Wl,-rpath,{ROOT}/build/bin"]
    subprocess.run(cmd, check=True)
    res = subprocess.run([str(exe), str(args.gguf), str(ids_path), str(gold_path)],
                         text=True, capture_output=True)
    print(res.stdout.strip())
    if res.returncode != 0:
        print(res.stderr.strip())
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
