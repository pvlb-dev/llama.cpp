"""TARDITS checkpoint -> GGUF converter.

One GGUF arch string ("tardits") carries all three families; `tardits.arch` selects the
graph branch. Complex tensors are stored as split f32 `.real` / `.imag` planes, flattened to
2-D where the math allows (see devops/gguf-bridge.md for the full mapping).

Usage:
    uv run python -m tardits2gguf.convert \
        --ckpt  ~/Projects/Deeps/LinA/.cache/rat2/rat_l1_45m_22k.pt \
        --config ~/Projects/Deeps/LinA/experiments/configs/fineweb/rat_l1_45m.yaml \
        --vocab ~/Projects/Deeps/LinA/.cache/kaggle/prep-out/fineweb/vocab.txt \
        -o ../models/tardits/rat45m.gguf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

import gguf
from gguf.constants import TokenType

DROPPED_SUFFIXES = (".tril", ".rope.t")


def info(msg: str) -> None:
    print(msg, file=sys.stderr)


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------

def load_checkpoint(path: Path) -> tuple[dict[str, torch.Tensor], object]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "model_state_dict" not in ck or "config" not in ck:
        raise SystemExit(f"{path}: not a tardits checkpoint (expected model_state_dict + config)")
    return ck["model_state_dict"], ck["config"]


def infer_arch(sd: dict[str, torch.Tensor]) -> str:
    keys = set(sd)
    if any(k.endswith(".sa.c_attn.weight") for k in keys):
        return "real"
    if any(k.endswith(".sa.gamma") for k in keys):
        return "rat"
    if any(k.endswith(".sa.rope.theta") for k in keys):
        return "hyper"
    raise SystemExit("cannot infer arch from state_dict keys; pass --arch")


def check_yaml_config(cfg, config_path: Path) -> None:
    """The checkpoint config is authoritative; the YAML must not disagree on model shape."""
    model = (yaml.safe_load(config_path.read_text()) or {}).get("model") or {}
    fields = ("level", "block_size", "vocab_size", "n_head", "n_embd", "n_layer",
              "dropout", "norm", "bidirectional")
    bad = [f"{f}: ckpt={getattr(cfg, f)!r} yaml={model[f]!r}"
           for f in fields if f in model and getattr(cfg, f) != model[f]]
    if bad:
        raise SystemExit("checkpoint/YAML config mismatch:\n  " + "\n  ".join(bad))


def load_vocab(path: Path, vocab_size: int) -> list[str]:
    text = path.read_text(encoding="utf-8")
    if len(text) != vocab_size:
        raise SystemExit(
            f"{path}: vocab has {len(text)} chars but the model has vocab_size={vocab_size}"
        )
    return list(text)


# ---------------------------------------------------------------------------
# planes / naming
# ---------------------------------------------------------------------------

class TensorSink:
    """Collects tensors, then hands them to the gguf writer and keeps them for verification."""

    def __init__(self) -> None:
        self.expected: dict[str, np.ndarray] = {}

    def add(self, name: str, arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise SystemExit(f"{name}: non-finite values")
        self.expected[name] = arr

    def add_planes(self, name: str, t: torch.Tensor) -> None:
        if not torch.is_complex(t):
            raise SystemExit(f"{name}: expected a complex tensor, got {t.dtype}")
        self.add(name + ".real", t.real.reshape(-1).numpy() if t.ndim == 0 else t.real.numpy())
        self.add(name + ".imag", t.imag.numpy())


def _proj_key(prefix: str, level: int) -> tuple[str, str]:
    return (f"{prefix}.linear.weight", f"{prefix}.linear.bias") if level == 1 else (
        f"{prefix}.weight", f"{prefix}.bias")


# ---------------------------------------------------------------------------
# per-family conversion
# ---------------------------------------------------------------------------


def spread_out_proj(W, b, C: int, hs: int, H: int) -> tuple[np.ndarray, np.ndarray]:
    """Fold the complex attention output projection into one real matrix.

    `build_attn` applies `wo` to the attention output directly, so a complex
    out_proj cannot stay as two planes there. Input order (llama.cpp attention
    output) is `[d + 2*hs*h]`, d < hs real part, d >= hs imag part of channel
    c = h*hs + (d % hs); output rows are plane-major [real channels, imag channels].
    """
    Wr = W.real.numpy()
    Wi = W.imag.numpy()
    two = 2 * C
    S = np.zeros((two, two), dtype=np.float32)
    for h in range(H):
        for d in range(2 * hs):
            ci = h * hs + (d if d < hs else d - hs)
            real_in = d < hs
            j = d + 2 * hs * h
            for co in range(C):
                if real_in:
                    S[co, j] = Wr[co, ci]
                    S[C + co, j] = Wi[co, ci]
                else:
                    S[co, j] = -Wi[co, ci]
                    S[C + co, j] = Wr[co, ci]
    bias = np.concatenate([b.real.numpy(), b.imag.numpy()]).astype(np.float32)
    return S, bias


def convert_hyper_or_rat(sink: TensorSink, sd, cfg, arch: str) -> None:
    level = int(cfg.level)
    C, H, L, V = int(cfg.n_embd), int(cfg.n_head), int(cfg.n_layer), int(cfg.vocab_size)
    hs = C // H
    hd = 2 ** (level - 1) if level > 0 else 1
    n = 2 ** level if level > 0 else 1
    used: set[str] = set()

    def take(key: str) -> torch.Tensor:
        if key not in sd:
            raise SystemExit(f"missing tensor {key}")
        used.add(key)
        return sd[key]

    def planes(name: str, key: str) -> None:
        t = take(key)
        if not torch.is_complex(t):
            raise SystemExit(f"{key}: expected complex tensor, got {t.dtype}")
        sink.add(name + ".real", t.real.numpy())
        sink.add(name + ".imag", t.imag.numpy())

    # embedding [V, C, hd] complex -> two [V, C*hd] planes
    emb = take("token_embedding.weight")
    if tuple(emb.shape) != (V, C, hd):
        raise SystemExit(f"token_embedding.weight: shape {tuple(emb.shape)} != {(V, C, hd)}")
    sink.add("token_embd.weight.real", emb.real.reshape(V, C * hd).numpy())
    sink.add("token_embd.weight.imag", emb.imag.reshape(V, C * hd).numpy())

    for i in range(L):
        for ck_suffix, gguf_name in (("q_proj", "attn_q"), ("k_proj", "attn_k"),
                                     ("v_proj", "attn_v"), ("out_proj", "attn_output")):
            w_key, b_key = _proj_key(f"blocks.{i}.sa.{ck_suffix}", level)
            if arch == "hyper" and ck_suffix == "out_proj":
                # applied inside build_attn as one real matrix; see spread_out_proj
                W = take(w_key)
                B = take(b_key)
                S, sb = spread_out_proj(W, B, C, hs, H)
                sink.add(f"blk.{i}.attn_output.weight", S)
                sink.add(f"blk.{i}.attn_output.bias", sb)
                continue
            planes(f"blk.{i}.{gguf_name}.weight", w_key)
            planes(f"blk.{i}.{gguf_name}.bias", b_key)

        for ck_suffix, gguf_name in (("w1", "ffn_gate"), ("w2", "ffn_up"), ("w3", "ffn_down")):
            w_key, b_key = _proj_key(f"blocks.{i}.sail.{ck_suffix}", level)
            if arch == "hyper" and ck_suffix == "out_proj":
                # applied inside build_attn as one real matrix; see spread_out_proj
                W = take(w_key)
                B = take(b_key)
                S, sb = spread_out_proj(W, B, C, hs, H)
                sink.add(f"blk.{i}.attn_output.weight", S)
                sink.add(f"blk.{i}.attn_output.bias", sb)
                continue
            planes(f"blk.{i}.{gguf_name}.weight", w_key)
            planes(f"blk.{i}.{gguf_name}.bias", b_key)

        for ck_suffix, gguf_name in (("ln1", "attn_norm"), ("ln2", "ffn_norm")):
            t = take(f"blocks.{i}.{ck_suffix}.weight")
            sink.add(f"blk.{i}.{gguf_name}.weight", t.reshape(C).numpy())

        if arch == "rat":
            gamma = take(f"blocks.{i}.sa.gamma")
            if tuple(gamma.shape) != (1, H, 1, hs, hs, hd):
                raise SystemExit(f"gamma[{i}]: shape {tuple(gamma.shape)} != {(1, H, 1, hs, hs, hd)}")
            g = gamma.reshape(H, hs * hs * hd)
            sink.add(f"blk.{i}.attn_gamma.weight.real", g.real.numpy())
            sink.add(f"blk.{i}.attn_gamma.weight.imag", g.imag.numpy())

        if arch == "hyper":
            theta = take(f"blocks.{i}.sa.rope.theta")
            if tuple(theta.shape) != (H, hs):
                raise SystemExit(f"rope.theta[{i}]: shape {tuple(theta.shape)} != {(H, hs)}")
            sink.add(f"blk.{i}.rope_theta.weight", theta.numpy())

            axis = take(f"blocks.{i}.sa.rope.axis_params")
            want = (H, hs, n - 1)
            if tuple(axis.shape) != want:
                raise SystemExit(f"rope.axis_params[{i}]: shape {tuple(axis.shape)} != {want}")
            norm = axis.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            u = (axis / norm).reshape(H, hs * (n - 1))
            sink.add(f"blk.{i}.rope_axis.weight", u.numpy())

    t = take("ln_f.weight")
    sink.add("output_norm.weight", t.reshape(C).numpy())

    # lm_head: real [V, C*n], rows channel-major in the model; store plane-major
    lm = take("lm_head.lin.weight")
    if tuple(lm.shape) != (V, C * n):
        raise SystemExit(f"lm_head.lin.weight: shape {tuple(lm.shape)} != {(V, C * n)}")
    perm = np.array(
        [c * n + k for c in range(C) for k in range(hd)]
        + [c * n + hd + k for c in range(C) for k in range(hd)],
        dtype=np.int64,
    )
    sink.add("output.weight", lm.numpy()[:, perm])

    drop_unused(sd, used, arch)


def convert_real(sink: TensorSink, sd, cfg, arch: str) -> None:
    C, L, V = int(cfg.n_embd), int(cfg.n_layer), int(cfg.vocab_size)
    hs = C // int(cfg.n_head)
    used: set[str] = set()

    def take(key: str) -> torch.Tensor:
        used.add(key)
        return sd[key]

    sink.add("token_embd.weight", take("token_embedding_table.weight").numpy())
    for i in range(L):
        sink.add(f"blk.{i}.attn_qkv.weight", take(f"blocks.{i}.sa.c_attn.weight").numpy())
        sink.add(f"blk.{i}.attn_output.weight", take(f"blocks.{i}.sa.proj.weight").numpy())
        sink.add(f"blk.{i}.attn_output.bias", take(f"blocks.{i}.sa.proj.bias").numpy())
        for ck_suffix, gguf_name in (("w", "ffn_gate"), ("v", "ffn_up"), ("out_proj", "ffn_down")):
            sink.add(f"blk.{i}.{gguf_name}.weight",
                     take(f"blocks.{i}.ffwd.{ck_suffix}.weight").numpy())
        sink.add(f"blk.{i}.attn_norm.weight", take(f"blocks.{i}.ln1.weight").numpy())
        sink.add(f"blk.{i}.ffn_norm.weight", take(f"blocks.{i}.ln2.weight").numpy())
    sink.add("output_norm.weight", take("ln_f.weight").numpy())
    sink.add("output.weight", take("lm_head.weight").numpy())
    sink.add("output.bias", take("lm_head.bias").numpy())
    drop_unused(sd, used, arch)


def drop_unused(sd, used: set[str], arch: str) -> None:
    leftover = [k for k in sd
                if k not in used and not any(k.endswith(s) or s in k for s in DROPPED_SUFFIXES)]
    if leftover:
        raise SystemExit(f"unconverted state_dict tensors ({arch}): {leftover[:10]}")


# ---------------------------------------------------------------------------
# write + verify
# ---------------------------------------------------------------------------

def write_metadata(writer: gguf.GGUFWriter, cfg, arch: str, tokens: list[str]) -> None:
    level = int(cfg.level)
    hd = 2 ** (level - 1) if level > 0 else 1
    n = 2 ** level if level > 0 else 1
    # standard llama.cpp hparams keys (base loader requires context/embd/block);
    # they are prefixed with the arch string, which differs per memory layout
    p = "tardits-hyper" if arch == "hyper" else "tardits"
    writer.add_uint32(f"{p}.context_length", int(cfg.block_size))
    writer.add_uint32(f"{p}.embedding_length", int(cfg.n_embd))
    writer.add_uint32(f"{p}.block_count", int(cfg.n_layer))
    writer.add_uint32(f"{p}.attention.head_count", int(cfg.n_head))
    writer.add_uint32(f"{p}.attention.head_count_kv", int(cfg.n_head))
    writer.add_float32(f"{p}.attention.layer_norm_rms_epsilon",
                       1.1920929e-7 if arch == "real" else 1e-6)
    writer.add_string("general.name",
                      f"tardits-{arch}-l{level}-{cfg.n_embd}x{cfg.n_layer}")
    writer.add_string("tardits.arch", arch)
    writer.add_uint32("tardits.level", level)
    writer.add_uint32("tardits.hyper_dim", hd)
    writer.add_uint32("tardits.n_real_dims", n)
    writer.add_uint32("tardits.block_size", int(cfg.block_size))
    writer.add_uint32("tardits.n_embd", int(cfg.n_embd))
    writer.add_uint32("tardits.n_head", int(cfg.n_head))
    writer.add_uint32("tardits.n_layer", int(cfg.n_layer))
    writer.add_uint32("tardits.vocab_size", int(cfg.vocab_size))
    writer.add_string("tardits.norm", str(cfg.norm))
    writer.add_bool("tardits.bidirectional", bool(cfg.bidirectional))
    writer.add_bool("tardits.gyrope", arch == "hyper")
    writer.add_string("tardits.storage", "split-re-im")
    writer.add_float32("tardits.dropout", float(cfg.dropout))
    writer.add_float32("tardits.norm_eps", 1.1920929e-7 if arch == "real" else 1e-6)
    writer.add_tokenizer_model("rwkv")
    writer.add_token_list(tokens)
    writer.add_token_types([TokenType.NORMAL] * len(tokens))


def verify(out: Path, expected: dict[str, np.ndarray]) -> None:
    reader = gguf.GGUFReader(str(out))
    got = {t.name: t for t in reader.tensors}
    missing = set(expected) - set(got)
    extra = set(got) - set(expected)
    if missing or extra:
        raise SystemExit(f"round-trip mismatch: missing={sorted(missing)[:5]} extra={sorted(extra)[:5]}")
    for name, arr in expected.items():
        data = np.asarray(got[name].data, dtype=np.float32).reshape(-1)
        if data.size != arr.size or not np.array_equal(data, arr.reshape(-1)):
            raise SystemExit(f"round-trip data mismatch: {name}")
    info(f"round-trip OK: {len(expected)} tensors")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Convert a TARDITS checkpoint to GGUF")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--config", type=Path, help="training YAML (validated, not required)")
    ap.add_argument("--vocab", type=Path, required=True, help="char vocab file from training")
    ap.add_argument("--arch", choices=("real", "hyper", "rat"), help="override arch inference")
    ap.add_argument("-o", "--out", type=Path, required=True)
    args = ap.parse_args(argv)

    sd, cfg = load_checkpoint(args.ckpt)
    arch = args.arch or infer_arch(sd)
    if args.config:
        check_yaml_config(cfg, args.config)
    tokens = load_vocab(args.vocab, int(cfg.vocab_size))

    sink = TensorSink()
    if arch == "real":
        convert_real(sink, sd, cfg, arch)
    else:
        convert_hyper_or_rat(sink, sd, cfg, arch)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(args.out), "tardits-hyper" if arch == "hyper" else "tardits")
    write_metadata(writer, cfg, arch, tokens)
    for name, arr in sink.expected.items():
        writer.add_tensor(name, arr)

    # header + kv first, then tensors, then close
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    verify(args.out, sink.expected)
    nbytes = sum(a.nbytes for a in sink.expected.values())
    info(f"wrote {args.out} ({nbytes / 1e6:.1f} MB tensors, {len(sink.expected)} tensors)")
    info(f"arch={arch} level={cfg.level} embd={cfg.n_embd} heads={cfg.n_head} "
         f"layers={cfg.n_layer} block={cfg.block_size} vocab={cfg.vocab_size}")


if __name__ == "__main__":
    main()
