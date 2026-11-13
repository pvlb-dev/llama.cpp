"""Create deterministic random-init TARDITS checkpoints (and goldens) for the parity fixtures.

The shipped checkpoints are level 1; levels 2-7 are covered by random-init models with small
dimensions (no training needed for a numeric parity test). Level 7 = 128 real hypercomplex
dimensions (the "arbitrary mathematical dimensions" case).

    cd tardits2gguf
    uv run python tools/make_random_fixtures.py --goldens

tardits builds a fresh CD table per HyperLinear module; at level 7 that is very slow, so the
generator patches it with the fast table from the converter before constructing the models.
"""
import argparse
import pathlib
import sys

import numpy as np
import torch

from tardits.models.base import ModelConfig
from tardits.models.hyper import HyperFormer
from tardits.models.rat import RAT

ROOT = pathlib.Path(__file__).resolve().parents[2]
LINA_VOCAB = pathlib.Path("/home/pvl/Projects/Deeps/LinA/.cache/kaggle/prep-out/fineweb/vocab.txt")
PROMPT = "The quick brown fox jumps over the lazy dog."

FIXTURES = {
    # HyperFormer (attention family, arch "tardits-hyper")
    "quat_random":     ("hyper", ModelConfig(level=2, block_size=64, vocab_size=96, n_head=4, n_embd=24, n_layer=4, dropout=0.1)),
    "oct_random":      ("hyper", ModelConfig(level=3, block_size=64, vocab_size=96, n_head=4, n_embd=8,  n_layer=3, dropout=0.1)),
    "sed_random":      ("hyper", ModelConfig(level=4, block_size=64, vocab_size=96, n_head=2, n_embd=4,  n_layer=2, dropout=0.1)),
    "hyper128_random": ("hyper", ModelConfig(level=7, block_size=64, vocab_size=96, n_head=2, n_embd=8,  n_layer=2, dropout=0.0)),
    # RAT (recurrent family, arch "tardits")
    "ratquat_random":  ("rat",   ModelConfig(level=2, block_size=64, vocab_size=96, n_head=4, n_embd=24, n_layer=4, dropout=0.1)),
    "ratoct_random":   ("rat",   ModelConfig(level=3, block_size=64, vocab_size=96, n_head=4, n_embd=8,  n_layer=3, dropout=0.1)),
    "ratsed_random":   ("rat",   ModelConfig(level=4, block_size=64, vocab_size=96, n_head=2, n_embd=4,  n_layer=2, dropout=0.1)),
    "rat128_random":   ("rat",   ModelConfig(level=7, block_size=64, vocab_size=96, n_head=2, n_embd=8,  n_layer=2, dropout=0.0)),
}


def patch_fast_cd_table() -> None:
    """tardits builds a fresh CD table per HyperLinear; at level 7 that is too slow."""
    import tardits.modules.core as core
    from tardits2gguf.convert import cd_table

    def fast_table(level: int):
        return torch.tensor(cd_table(level), dtype=torch.float32)

    core._cd_multiplication_table = fast_table


def prompt_ids(vocab_path: pathlib.Path, n_vocab: int) -> list[int]:
    chars = vocab_path.read_text(encoding="utf-8").split("\n")[0]
    return [chars.index(ch) if ch in chars else n_vocab - 1 for ch in PROMPT]


def dump_goldens(model, arch: str, cfg: ModelConfig, ids: list[int], out_dir: pathlib.Path, name: str) -> None:
    """Parity goldens: hyper = full forward, rat = the step recurrence (never the scan)."""
    with torch.no_grad():
        if arch == "hyper":
            logits, _ = model(torch.tensor([ids]))
            logits = logits[0].numpy()
        else:
            hs = cfg.n_embd // cfg.n_head
            states = [torch.zeros(1, cfg.n_head, hs, hs, 2 ** (cfg.level - 1), dtype=torch.complex64)
                      for _ in model.blocks]
            rows = []
            for pos in range(len(ids)):
                lg, states = model.step(torch.tensor([[ids[pos]]]), states, pos)
                rows.append(lg[0, -1].numpy())
            logits = np.stack(rows, 0)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"{name}.npz", prompt_ids=np.array(ids), logits=logits)
    logits[-1].astype(np.float32).tofile(out_dir / f"{name}_last.f32")
    logits[0].astype(np.float32).tofile(out_dir / f"{name}_t0.f32")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", type=pathlib.Path, default=ROOT / "models" / "tardits")
    ap.add_argument("--goldens-dir", type=pathlib.Path, default=ROOT / "tardits2gguf" / "goldens")
    ap.add_argument("--vocab", type=pathlib.Path, default=LINA_VOCAB)
    ap.add_argument("--goldens", action="store_true", help="also dump prompt logits for the parity suite")
    args = ap.parse_args()

    patch_fast_cd_table()
    args.models_dir.mkdir(parents=True, exist_ok=True)
    ids = prompt_ids(args.vocab, 96)

    for name, (arch, cfg) in FIXTURES.items():
        torch.manual_seed(0)
        model = (RAT if arch == "rat" else HyperFormer)(cfg).eval()
        path = args.models_dir / f"{name}.pt"
        torch.save({"model_state_dict": model.state_dict(), "config": cfg}, path)
        print(f"{path}: arch={arch} level={cfg.level} C={cfg.n_embd} H={cfg.n_head} L={cfg.n_layer}")
        if args.goldens:
            dump_goldens(model, arch, cfg, ids, args.goldens_dir, name)
            print(f"  goldens -> {args.goldens_dir}/{name}.npz")


if __name__ == "__main__":
    main()
