"""Colab-side orchestrator: tokenize FineWeb once, then train the HyperFormer.

Everything is configured through environment variables so the harness can pass the full
set on every `colab exec` call (the kernel keeps env vars between execs):

    TOKENS, LEVEL, N_EMBD, N_HEAD, N_LAYER, BLOCK, BATCH, LR, MAX_TOKENS,
    OUT_DIR, TOKENS_FILE, TOKENIZER_ID, CKPT_EVERY_S, SAMPLE_EVERY_S

Prep is skipped when TOKENS_FILE already exists, so a resumed session reuses the tokens.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOKENS_FILE = os.environ.get("TOKENS_FILE", "/content/tokens.npy")

if not os.path.exists(TOKENS_FILE):
    print(f"[run] tokenizing -> {TOKENS_FILE}", flush=True)
    subprocess.run([
        sys.executable, os.path.join(HERE, "prepare_tokens.py"),
        "--tokens", os.environ.get("TOKENS", "200000000"),
        "--out", TOKENS_FILE,
        "--tokenizer-id", os.environ.get("TOKENIZER_ID", "HuggingFaceTB/SmolLM2-135M"),
    ], check=True)
else:
    print(f"[run] reusing {TOKENS_FILE}", flush=True)

cmd = [
    sys.executable, os.path.join(HERE, "train_hyper.py"),
    "--tokens-file", TOKENS_FILE,
    "--out-dir", os.environ.get("OUT_DIR", "/content/drive/MyDrive/tardits/runs/hyper-l2-smollm2"),
    "--level", os.environ.get("LEVEL", "2"),
    "--n-embd", os.environ.get("N_EMBD", "160"),
    "--n-head", os.environ.get("N_HEAD", "8"),
    "--n-layer", os.environ.get("N_LAYER", "6"),
    "--block", os.environ.get("BLOCK", "512"),
    "--batch", os.environ.get("BATCH", "16"),
    "--lr", os.environ.get("LR", "3e-4"),
    "--max-tokens", os.environ.get("MAX_TOKENS", "300000000"),
    "--tokenizer-id", os.environ.get("TOKENIZER_ID", "HuggingFaceTB/SmolLM2-135M"),
    "--ckpt-every-s", os.environ.get("CKPT_EVERY_S", "900"),
    "--sample-every-s", os.environ.get("SAMPLE_EVERY_S", "1800"),
    "--model-every-s", os.environ.get("MODEL_EVERY_S", "1800"),
]
print("[run] " + " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)
