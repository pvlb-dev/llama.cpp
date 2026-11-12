"""Train a TARDITS HyperFormer (hypercomplex transformer) on a flat token array.

Self-contained loop (no tardits Trainer dependency beyond the model + modules), because
Colab runs must be resumable from Drive checkpoints and log evidence continuously.

    python train_hyper.py --tokens-file /content/tokens.npy \
        --out-dir /content/drive/MyDrive/tardits/runs/quat-smollm2-e1

Checkpoint layout (Drive, small): out-dir/ckpt.pt (model+optimizer+step+tokens), out-dir/train.jsonl,
out-dir/samples.txt, out-dir/manifest.json. A local copy also lands in /content/ckpt.pt.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from tardits.models.base import ModelConfig
from tardits.models.hyper import HyperFormer


def lr_at(step: int, args: argparse.Namespace, total_steps: int) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    prog = (step - args.warmup) / max(1, total_steps - args.warmup)
    prog = min(1.0, max(0.0, prog))
    min_lr = args.lr * args.min_lr_frac
    return min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def get_batch(data: np.ndarray, block: int, batch: int, device: torch.device):
    hi = len(data) - block - 1
    ix = np.random.randint(0, hi, size=batch)
    x = np.stack([data[i:i + block] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + 1 + block] for i in ix]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


@torch.no_grad()
def sample(model, tokenizer, prompt: str, n_new: int, device) -> str:
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    for _ in range(n_new):
        logits, _ = model(ids)
        nxt = torch.argmax(logits[0, -1]).view(1, 1)
        ids = torch.cat([ids, nxt], dim=1)
    return tokenizer.decode(ids[0].tolist())


def save_ckpt(path: str, model, opt, step: int, tokens_seen: int, cfg_dict: dict) -> None:
    tmp = path + ".tmp"
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "step": step,
        "tokens_seen": tokens_seen,
        "config": cfg_dict,
    }, tmp)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens-file", type=str, default="/content/tokens.npy")
    ap.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/tardits/runs/hyper-l2")
    ap.add_argument("--local-ckpt", type=str, default="/content/ckpt.pt")
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--n-embd", type=int, default=160)
    ap.add_argument("--n-head", type=int, default=8)
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--max-tokens", type=int, default=300_000_000)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--ckpt-every-s", type=float, default=900)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--sample-every-s", type=float, default=1800)
    ap.add_argument("--model-every-s", type=float, default=1800,
                    help="write an inference-only snapshot (model+config, ~200MB) this often")
    ap.add_argument("--vocab-size", type=int, default=0)
    ap.add_argument("--tokenizer-id", type=str, default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--prompt", type=str, default="The quick brown fox")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "train.jsonl")
    samples_path = os.path.join(args.out_dir, "samples.txt")
    model_state_path = os.path.join(args.out_dir, "model_state.pt")
    ckpt_path = os.path.join(args.out_dir, "ckpt.pt")

    def log(rec: dict) -> None:
        rec = {"t": time.time(), **rec}
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    data = np.load(args.tokens_file, mmap_mode="r")
    manifest_in = args.tokens_file + ".json"
    vocab_size = args.vocab_size
    tokenizer = None
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_id)
        if vocab_size == 0:
            vocab_size = len(tokenizer)
    except Exception as exc:  # sampling is optional
        log({"warn": f"no tokenizer: {exc}"})
    if vocab_size == 0:
        with open(manifest_in, "r", encoding="utf-8") as f:
            vocab_size = int(json.load(f)["vocab_size"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig(level=args.level, block_size=args.block, vocab_size=vocab_size,
                      n_head=args.n_head, n_embd=args.n_embd, n_layer=args.n_layer,
                      dropout=args.dropout)
    cfg_dict = dict(level=cfg.level, block_size=cfg.block_size, vocab_size=cfg.vocab_size,
                    n_head=cfg.n_head, n_embd=cfg.n_embd, n_layer=cfg.n_layer,
                    dropout=cfg.dropout)
    model = HyperFormer(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log({"event": "start", "params": n_params, "vocab": vocab_size,
         "tokens_available": int(len(data)), "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else ""})
    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"model": cfg_dict, "params": n_params, "tokenizer_id": args.tokenizer_id,
                   "tokens_file": args.tokens_file, "tokens_available": int(len(data))}, f, indent=2)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)

    start_step = 0
    tokens_seen = 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        start_step = int(ck["step"])
        tokens_seen = int(ck.get("tokens_seen", 0))
        log({"event": "resume", "step": start_step, "tokens_seen": tokens_seen})

    steps_per_token_block = args.batch * args.block
    total_steps = max(1, args.max_tokens // steps_per_token_block)
    t_last_ckpt = time.time()
    t_last_model = time.time()
    t_last_sample = time.time()
    t0 = time.time()
    tokens_at_start = tokens_seen

    model.train()
    for step in range(start_step, total_steps):
        lr = lr_at(step, args, total_steps)
        for g in opt.param_groups:
            g["lr"] = lr

        x, y = get_batch(data, args.block, args.batch, device)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        tokens_seen += steps_per_token_block
        if (step + 1) % args.log_every == 0:
            dt = time.time() - t0
            log({"event": "step", "step": step + 1, "tokens": tokens_seen,
                 "loss": round(float(loss.item()), 4), "lr": f"{lr:.2e}",
                 "tok_s": int((tokens_seen - tokens_at_start) / max(1e-9, dt))})

        now = time.time()
        if now - t_last_ckpt > args.ckpt_every_s:
            save_ckpt(ckpt_path, model, opt, step + 1, tokens_seen, cfg_dict)
            if os.path.isdir(os.path.dirname(args.local_ckpt) or "."):
                save_ckpt(args.local_ckpt, model, opt, step + 1, tokens_seen, cfg_dict)
            log({"event": "ckpt", "step": step + 1, "tokens": tokens_seen,
                 "path": ckpt_path})
            t_last_ckpt = now

        if now - t_last_model > args.model_every_s:
            # inference-only snapshot: small enough to pull off Colab between crashes
            save_ckpt(model_state_path, model, opt, step + 1, tokens_seen, cfg_dict)
            log({"event": "model_snapshot", "step": step + 1, "tokens": tokens_seen,
                 "path": model_state_path})
            t_last_model = now

        if tokenizer is not None and now - t_last_sample > args.sample_every_s:
            model.eval()
            text = sample(model, tokenizer, args.prompt, 48, device)
            model.train()
            with open(samples_path, "a", encoding="utf-8") as f:
                f.write(f"step {step + 1} tokens {tokens_seen} lr {lr:.2e}\n{text}\n---\n")
            log({"event": "sample", "step": step + 1, "text": text})
            t_last_sample = now

    save_ckpt(ckpt_path, model, opt, total_steps, tokens_seen, cfg_dict)
    with open(os.path.join(args.out_dir, "DONE"), "w", encoding="utf-8") as f:
        f.write(f"step {total_steps} tokens {tokens_seen}\n")
    log({"event": "done", "step": total_steps, "tokens": tokens_seen})


if __name__ == "__main__":
    main()
