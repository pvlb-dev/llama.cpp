"""Create deterministic random-init TARDITS checkpoints for the level 2-4 parity fixtures.

The shipped checkpoints are level 1; levels 2-4 are covered by random-init models with
the shipped configs' dimensions (no training needed for a numeric parity test).

    uv run python tools/make_random_fixtures.py [models_dir]
"""
import pathlib
import sys

import torch

from tardits.models.base import ModelConfig
from tardits.models.hyper import HyperFormer
from tardits.models.rat import RAT

FIXTURES = {
    # HyperFormer (attention family, arch "tardits-hyper")
    "quat_random":     ("hyper", ModelConfig(level=2, block_size=64, vocab_size=96, n_head=4, n_embd=24, n_layer=4, dropout=0.1)),
    "oct_random":      ("hyper", ModelConfig(level=3, block_size=64, vocab_size=96, n_head=4, n_embd=8,  n_layer=3, dropout=0.1)),
    "sed_random":      ("hyper", ModelConfig(level=4, block_size=64, vocab_size=96, n_head=2, n_embd=4,  n_layer=2, dropout=0.1)),
    # RAT (recurrent family, arch "tardits")
    "ratquat_random":  ("rat",   ModelConfig(level=2, block_size=64, vocab_size=96, n_head=4, n_embd=24, n_layer=4, dropout=0.1)),
    "ratoct_random":   ("rat",   ModelConfig(level=3, block_size=64, vocab_size=96, n_head=4, n_embd=8,  n_layer=3, dropout=0.1)),
    "ratsed_random":   ("rat",   ModelConfig(level=4, block_size=64, vocab_size=96, n_head=2, n_embd=4,  n_layer=2, dropout=0.1)),
}


def main() -> None:
    out_dir = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "../models/tardits")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (arch, cfg) in FIXTURES.items():
        torch.manual_seed(0)
        model = (RAT if arch == "rat" else HyperFormer)(cfg).eval()
        path = out_dir / f"{name}.pt"
        torch.save({"model_state_dict": model.state_dict(), "config": cfg}, path)
        print(f"{path}: arch={arch} level={cfg.level} C={cfg.n_embd} H={cfg.n_head} L={cfg.n_layer}")


if __name__ == "__main__":
    main()
