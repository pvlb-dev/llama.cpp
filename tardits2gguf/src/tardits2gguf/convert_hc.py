"""Level >= 2 (hypercomplex) conversion for both TARDITS families.

Owns the CD-level GGUF tensor layout: one real tensor per activation, n = 2^level
components interleaved per channel, every hypercomplex linear pre-spread into a real
matrix by probing the reference module.

- arch == "hyper": GyRoPE theta/axis tensors
- arch == "rat":   gamma tensor [n, hs_v, hs_k, H] for the fused hypercomplex scan

This module is imported by convert.py for level >= 2 checkpoints; the level-1 path stays
in convert.py (plane pairs) to keep byte-identical GGUFs.
"""
import numpy as np
import torch

from .convert import (TensorSink, drop_unused, hc_interleaved, permute_lm_head_hc,
                      spread_hyperlinear)


def convert_hc(sink: TensorSink, sd: dict, cfg, arch: str) -> None:
    level = int(cfg.level)
    C, H, L, V = int(cfg.n_embd), int(cfg.n_head), int(cfg.n_layer), int(cfg.vocab_size)
    hs = C // H
    hd = 2 ** (level - 1)
    n = 2 ** level
    used: set[str] = set()

    def take(key: str) -> torch.Tensor:
        if key not in sd:
            raise SystemExit(f"missing tensor {key}")
        used.add(key)
        return sd[key]

    emb = take("token_embedding.weight")
    if tuple(emb.shape) != (V, C, hd):
        raise SystemExit(f"token_embedding.weight: shape {tuple(emb.shape)} != {(V, C, hd)}")
    sink.add("token_embd.weight", hc_interleaved(emb).reshape(V, C * n))

    for i in range(L):
        for ck_suffix, gguf_name in (("q_proj", "attn_q"), ("k_proj", "attn_k"),
                                     ("v_proj", "attn_v"), ("out_proj", "attn_output")):
            W = take(f"blocks.{i}.sa.{ck_suffix}.weight")
            b = take(f"blocks.{i}.sa.{ck_suffix}.bias")
            M, bi = spread_hyperlinear(W, b, level)
            sink.add(f"blk.{i}.{gguf_name}.weight", M)
            sink.add(f"blk.{i}.{gguf_name}.bias", bi)

        for ck_suffix, gguf_name in (("w1", "ffn_gate"), ("w2", "ffn_up"), ("w3", "ffn_down")):
            W = take(f"blocks.{i}.sail.{ck_suffix}.weight")
            b = take(f"blocks.{i}.sail.{ck_suffix}.bias")
            M, bi = spread_hyperlinear(W, b, level)
            sink.add(f"blk.{i}.{gguf_name}.weight", M)
            sink.add(f"blk.{i}.{gguf_name}.bias", bi)

        for ck_suffix, gguf_name in (("ln1", "attn_norm"), ("ln2", "ffn_norm")):
            sink.add(f"blk.{i}.{gguf_name}.weight", take(f"blocks.{i}.{ck_suffix}.weight").reshape(C).numpy())

        if arch == "rat":
            gamma = take(f"blocks.{i}.sa.gamma")
            if tuple(gamma.shape) != (1, H, 1, hs, hs, hd):
                raise SystemExit(f"gamma[{i}]: shape {tuple(gamma.shape)} != {(1, H, 1, hs, hs, hd)}")
            # [H, hs_v, hs_k, n] -> ggml ne (n, hs_v, hs_k, H)
            g = hc_interleaved(gamma.reshape(H, hs, hs, hd))
            g = np.transpose(g, (0, 2, 1, 3))
            sink.add(f"blk.{i}.attn_gamma.weight", g)
        else:
            theta = take(f"blocks.{i}.sa.rope.theta")
            if tuple(theta.shape) != (H, hs):
                raise SystemExit(f"rope.theta[{i}]: shape {tuple(theta.shape)} != {(H, hs)}")
            sink.add(f"blk.{i}.rope_theta.weight", theta.numpy())
            axis = take(f"blocks.{i}.sa.rope.axis_params")            # [H, hs, n-1]
            if tuple(axis.shape) != (H, hs, n - 1):
                raise SystemExit(f"rope.axis_params[{i}]: shape {tuple(axis.shape)} != {(H, hs, n-1)}")
            u = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            sink.add(f"blk.{i}.rope_axis.weight", u.numpy())

    sink.add("output_norm.weight", take("ln_f.weight").reshape(C).numpy())
    lm = take("lm_head.lin.weight")
    if tuple(lm.shape) != (V, C * n):
        raise SystemExit(f"lm_head.lin.weight: shape {tuple(lm.shape)} != {(V, C*n)}")
    sink.add("output.weight", permute_lm_head_hc(lm, level))

    drop_unused(sd, used, arch)
