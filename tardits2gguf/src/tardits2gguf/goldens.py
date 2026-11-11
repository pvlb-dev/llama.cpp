"""Record PyTorch reference outputs for the C++ parity tests.

The RAT golden is the **recurrence** (`RAT.step` loop), never the training de Moivre scan:
they disagree by ~1e-3..1e-2 absolute on trained `gamma` (LinA #23). The scan logits are
recorded too, only to document the drift.

Usage:
    uv run python -m tardits2gguf.goldens \
        --ckpt ~/Projects/Deeps/LinA/.cache/rat2/rat_l1_45m_22k.pt \
        --vocab ~/Projects/Deeps/LinA/.cache/kaggle/prep-out/fineweb/vocab.txt \
        -o goldens/rat45m

Writes `<out>.npz` (prompt_ids, logits [T,V], greedy) and `<out>.json` (metadata + drift).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from tardits.models.hyper import HyperFormer
from tardits.models.rat import RAT

PROMPT = "The quick brown fox jumps over the lazy dog."


def info(msg: str) -> None:
    print(msg, file=sys.stderr)


def load_inputs(ckpt: Path, vocab: Path):
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = sd["config"]
    chars = list(vocab.read_text(encoding="utf-8"))
    if len(chars) != cfg.vocab_size:
        raise SystemExit(f"vocab has {len(chars)} chars, model has {cfg.vocab_size}")
    stoi = {c: i for i, c in enumerate(chars)}
    return sd["model_state_dict"], cfg, stoi


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    unknown = sorted({c for c in text if c not in stoi})
    if unknown:
        raise SystemExit(f"prompt contains chars outside the vocab: {unknown!r}")
    return [stoi[c] for c in text]


def rat_goldens(model: RAT, ids: torch.Tensor, n_greedy: int):
    T = ids.shape[1]
    states = model.init_states(1, torch.device("cpu"))
    step_logits = []
    for pos in range(T):
        lg, states = model.step(ids[:, pos:pos + 1], states, pos)
        step_logits.append(lg[:, -1, :].clone())
    step_logits = torch.stack(step_logits, dim=1)  # [1,T,V]

    scan_logits, _ = model(ids)
    drift_abs = float((scan_logits - step_logits).abs().max())
    drift_rel = drift_abs / float(step_logits.abs().max())

    # greedy continuation: sample from the prefill logits, then feed the sampled token
    greedy = []
    lg = step_logits[0, -1]
    pos = T
    for _ in range(n_greedy):
        nxt = int(lg.argmax())
        greedy.append(nxt)
        lg, states = model.step(torch.tensor([[nxt]]), states, pos)
        lg = lg[0, -1]
        pos += 1
    return step_logits, np.array(greedy), {"scan_abs_drift": drift_abs, "scan_rel_drift": drift_rel}


def hyper_goldens(model: HyperFormer, ids: torch.Tensor, n_greedy: int):
    with torch.no_grad():
        logits, _ = model(ids)  # no KV cache in the Python model; full-window forward
        greedy = []
        cur = ids
        for _ in range(n_greedy):
            lg, _ = model(cur)
            nxt = int(lg[0, -1].argmax())
            greedy.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]])], dim=1)
    return logits, np.array(greedy), {}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Dump PyTorch goldens for C++ parity")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--text", default=PROMPT)
    ap.add_argument("--greedy", type=int, default=8)
    ap.add_argument("-o", "--out", type=Path, required=True, help="output prefix (no extension)")
    args = ap.parse_args(argv)

    sd, cfg, stoi = load_inputs(args.ckpt, args.vocab)
    ids = torch.tensor([encode(args.text, stoi)], dtype=torch.long)
    arch = "rat" if any(k.endswith(".sa.gamma") for k in sd) else "hyper"

    if arch == "rat":
        model = RAT(cfg)
        model.load_state_dict(sd, strict=True)
        model.eval()
        n_params = model.get_num_params()
        with torch.no_grad():
            logits, greedy, extra = rat_goldens(model, ids, args.greedy)
    else:
        model = HyperFormer(cfg)
        model.load_state_dict(sd, strict=True)
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        with torch.no_grad():
            logits, greedy, extra = hyper_goldens(model, ids, args.greedy)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out.with_suffix(".npz"),
        prompt_ids=ids[0].numpy().astype(np.int32),
        logits=logits[0].numpy().astype(np.float32),
        greedy=greedy.astype(np.int32),
    )
    np.asarray(logits[0, -1].numpy(), dtype=np.float32).tofile(
        args.out.as_posix() + "_last.f32"
    )
    meta = {
        "arch": arch,
        "checkpoint": str(args.ckpt),
        "vocab": str(args.vocab),
        "text": args.text,
        "config": {k: getattr(cfg, k) for k in
                   ("level", "block_size", "vocab_size", "n_head", "n_embd", "n_layer",
                    "dropout", "norm", "bidirectional")},
        "params_floats": int(n_params),
        "reference": "RAT.step recurrence" if arch == "rat" else "HyperFormer.forward",
        "torch": torch.__version__,
        "tolerance_note": "f32: expect ~1e-4 relative, never bit-exact; the RAT scan is NOT a reference",
        **extra,
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    info(f"wrote {args.out.with_suffix('.npz')} (T={ids.shape[1]}, V={cfg.vocab_size}, "
         f"greedy={greedy.tolist()})")
    if extra:
        info(f"scan-vs-step drift: abs={extra['scan_abs_drift']:.3e} rel={extra['scan_rel_drift']:.3e}")


if __name__ == "__main__":
    main()
