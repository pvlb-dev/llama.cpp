"""Tokenize a FineWeb stream with a HuggingFace tokenizer into a flat uint16 .npy file.

Used on Colab before training a TARDITS model with a real BPE tokenizer (SmolLM2, 49k
vocab < 65536, so uint16 is enough). Documents are concatenated without separators; a
training window may span document boundaries (same as the character-level pipeline).

    python prepare_tokens.py --tokens 200_000_000 --out /content/tokens.npy
"""
import argparse
import json
import os
import time

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=200_000_000)
    ap.add_argument("--out", type=str, default="/content/tokens.npy")
    ap.add_argument("--tokenizer-id", type=str, default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb")
    ap.add_argument("--dataset-name", type=str, default="sample-10BT")
    ap.add_argument("--log", type=str, default="")
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    log_path = args.log or os.path.join(os.path.dirname(args.out) or ".", "prepare_tokens.log")

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()

    tok = AutoTokenizer.from_pretrained(args.tokenizer_id)
    vocab_size = len(tok)
    if vocab_size > 65535:
        raise SystemExit(f"vocab {vocab_size} does not fit uint16")
    log(f"tokenizer {args.tokenizer_id} vocab={vocab_size}")

    ds = load_dataset(args.dataset, name=args.dataset_name, split="train", streaming=True)

    buf = np.empty(args.tokens, dtype=np.uint16)
    n = 0
    t0 = time.time()
    last_report = 0
    texts: list[str] = []

    for row in ds:
        texts.append(row["text"])
        if len(texts) < 512:
            continue
        enc = tok(texts, add_special_tokens=False)["input_ids"]
        texts = []
        for ids in enc:
            take = min(len(ids), args.tokens - n)
            buf[n:n + take] = np.asarray(ids[:take], dtype=np.uint16)
            n += take
            if n >= args.tokens:
                break
        if n - last_report >= 10_000_000:
            last_report = n
            dt = time.time() - t0
            log(f"tokens {n/1e6:.1f}M/{args.tokens/1e6:.0f}M  {n/dt/1e3:.0f}k tok/s")
        if n >= args.tokens:
            break

    np.save(args.out, buf[:n])
    manifest = {
        "out": args.out,
        "tokens": int(n),
        "vocab_size": int(vocab_size),
        "tokenizer_id": args.tokenizer_id,
        "dataset": f"{args.dataset}:{args.dataset_name}",
        "bytes": int(os.path.getsize(args.out)),
        "seconds": round(time.time() - t0, 1),
    }
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    log(f"wrote {args.out}: {manifest}")


if __name__ == "__main__":
    main()
