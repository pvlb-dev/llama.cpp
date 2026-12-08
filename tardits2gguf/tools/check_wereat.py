"""Reference + parity check for a WereRAT / Tesseract checkpoint against the GGUF in llama.cpp.

Rebuilds the PyTorch reference from the hijack checkpoint without importing `hijack`:

    teacher E (SmolLM2) -> in_proj -> level-1 complex RAT trunk -> ln_f
    -> out_proj -> tied E head            (loss.target=post_norm => no teacher out_norm)

Goldens are the **step recurrence** (the same math as `ggml_tardits_scan`), not the
de Moivre scan; the scan drift is printed for documentation (LinA #23 behaviour).

Requires the `transformers` package for the teacher weights, e.g.:

    HF_HOME=$PWD/../.hf-cache HF_HUB_OFFLINE=1 \
    uv run --with transformers python tools/check_wereat.py

Then compares the GGUF against those goldens with the C++ harness `tardits_parity_ids`
(built automatically if missing).
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

from tardits.models.base import ModelConfig as TrunkConfig
from tardits.models.rat import RAT

ROOT = pathlib.Path(__file__).resolve().parents[2]

PROMPTS = [
    "Tessa says:",
    "The most important thing about human conversation is",
    "Once upon a time",
    ("Tessa says: The most important thing about human conversation is that it is about "
     "knowing how to listen, and about knowing when to speak. It is also about being able "
     "to ask good questions and being willing to learn from the answers you get."),
]


def load_reference(ckpt_path: pathlib.Path, teacher_id: str, teacher_dtype: str = "float32"):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    teacher_emb = None
    if "hijack_config" in ck:
        hc = ck["hijack_config"]
        mcfg = hc["model"]
        target = hc["loss"]["target"]
    else:
        hc = ck["config"]
        mcfg = hc["model"]
        target = hc.get("loss", {}).get("target", "post_norm")
        teacher_emb = ck["teacher_tensors"]["embedding"].float()
    level, n_embd, n_head, n_layer = (int(mcfg[k]) for k in ("level", "n_embd", "n_head", "n_layer"))
    hs = n_embd // n_head
    hd = 2 ** (level - 1)
    assert level == 1 and target in ("post_norm", "pre_norm")

    trunk = RAT(TrunkConfig(level=level, block_size=int(mcfg["block_size"]), vocab_size=1,
                            n_head=n_head, n_embd=n_embd, n_layer=n_layer, dropout=0.0))
    trunk.load_state_dict({k: v for k, v in sd.items()
                           if k.startswith("blocks.") or k == "ln_f.weight"}, strict=False)
    trunk.eval()

    W_in = sd["bridges.in_proj.weight"]
    b_in = sd["bridges.in_proj.bias"]
    W_out = sd["bridges.out_proj.weight"]
    head_norm = target == "pre_norm"

    if teacher_emb is not None:
        E = teacher_emb
    else:
        from transformers import AutoModelForCausalLM
        teacher = AutoModelForCausalLM.from_pretrained(teacher_id, dtype=teacher_dtype)
        teacher.eval()
        E = teacher.get_input_embeddings().weight.detach().float()

    def to_complex(z):
        r = z.reshape(*z.shape[:-1], n_embd, hd, 2)
        return torch.complex(r[..., 0], r[..., 1])

    def to_real(h):
        return torch.stack([h.real, h.imag], dim=-1).flatten(start_dim=-3)

    def embed(ids):
        return to_complex(F.linear(E[ids], W_in, b_in))

    def head(h):
        z = F.linear(to_real(h), W_out)
        if head_norm:  # not expected for this checkpoint
            raise SystemExit("head_norm=True reference path is not implemented")
        return F.linear(z, E)

    return trunk, embed, head, E, (hs, hd, n_head, n_layer)


def scan_logits(trunk, embed, head, ids):
    with torch.no_grad():
        x = embed(torch.tensor([ids]))
        for block in trunk.blocks:
            x = block(x)
        return head(trunk.ln_f(x))[0, -1].float()


def step_logits(trunk, embed, head, ids, dims):
    hs, hd, n_head, n_layer = dims
    states = [torch.zeros(1, n_head, hs, hs, hd, dtype=torch.complex64) for _ in range(n_layer)]
    logits = None
    with torch.no_grad():
        for pos, tok_id in enumerate(ids):
            x = embed(torch.tensor([[tok_id]]))
            for i, (block, st) in enumerate(zip(trunk.blocks, states)):
                x, st = block.step(x, st, pos)
                states[i] = st
            logits = head(trunk.ln_f(x))
    return logits[0, -1].float()


def ensure_harness(cxx: str) -> pathlib.Path:
    exe = ROOT / "build" / "tardits_parity_ids"
    src = ROOT / "tardits2gguf" / "tools" / "tardits_parity_ids.cpp"
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        subprocess.run([cxx, "-O2", "-std=c++17", f"-I{ROOT}/include", f"-I{ROOT}/ggml/include",
                        str(src), "-o", str(exe), f"-L{ROOT}/build/bin",
                        "-lllama", "-lggml", "-lggml-base", f"-Wl,-rpath,{ROOT}/build/bin"],
                       check=True)
    return exe


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="WereRAT/Tesseract reference + llama.cpp parity")
    ap.add_argument("--ckpt", type=pathlib.Path,
                    default=ROOT / "models/wereat/tessa-step31500-infer.pt")
    ap.add_argument("--gguf", type=pathlib.Path,
                    default=ROOT / "models/wereat/tessa-step31500.gguf")
    ap.add_argument("--tokenizer", type=pathlib.Path,
                    default=ROOT / "build/tokenizers/smollm2/tokenizer.json")
    ap.add_argument("--teacher-id", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--work-dir", type=pathlib.Path, default=ROOT / "build/wereat-check")
    ap.add_argument("--tolerance", type=float, default=1e-4)
    ap.add_argument("--cxx", default="g++")
    args = ap.parse_args(argv)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(args.tokenizer))
    trunk, embed, head, E, dims = load_reference(args.ckpt, args.teacher_id)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    harness = ensure_harness(args.cxx)

    failed = 0
    for idx, prompt in enumerate(PROMPTS):
        ids = tok.encode(prompt, add_special_tokens=False).ids
        step = step_logits(trunk, embed, head, ids, dims)
        scan = scan_logits(trunk, embed, head, ids)
        drift = float((scan - step).abs().max())
        ids_path = args.work_dir / f"ids_{idx}.bin"
        gold_path = args.work_dir / f"gold_{idx}.f32"
        np.asarray(ids, dtype=np.int32).tofile(ids_path)
        step.numpy().astype(np.float32).tofile(gold_path)
        r = subprocess.run([str(harness), str(args.gguf), str(ids_path), str(gold_path)],
                           capture_output=True, text=True)
        line = next((l for l in r.stdout.splitlines() if l.startswith("ids ")), r.stdout.strip())
        ok = r.returncode == 0
        failed += 0 if ok else 1
        print(f"[{idx}] {prompt[:48]!r}... T={len(ids)} scan_drift={drift:.3e} "
              f"{line} -> {'PASS' if ok else 'FAIL'}")
    print(f"{len(PROMPTS) - failed}/{len(PROMPTS)} PASS (tolerance {args.tolerance:g})")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
