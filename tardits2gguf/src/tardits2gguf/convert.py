"""TARDITS checkpoint -> GGUF converter.

One GGUF arch string ("tardits") carries all three families; `tardits.arch` selects the
graph branch. Complex tensors are stored as split f32 `.real` / `.imag` planes, flattened to
2-D where the math allows (see AGENTS.d/gguf-bridge.md for the full mapping).

Usage:
    uv run python -m tardits2gguf.convert \
        --ckpt  ~/Projects/Deeps/LinA/.cache/rat2/rat_l1_45m_22k.pt \
        --config ~/Projects/Deeps/LinA/experiments/configs/fineweb/rat_l1_45m.yaml \
        --vocab ~/Projects/Deeps/LinA/.cache/kaggle/prep-out/fineweb/vocab.txt \
        -o ../models/tardits/rat45m.gguf
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
from dataclasses import dataclass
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
    cfg = ck["config"]
    if isinstance(cfg, dict):
        # training checkpoints may store the config as a plain dict (see colab/train_hyper.py)
        from tardits.models.base import ModelConfig
        cfg = ModelConfig(**cfg)
    return ck["model_state_dict"], cfg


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


@dataclass
class BPETokenizer:
    """Everything llama.cpp needs for a GPT-2/ByteLevel BPE vocabulary."""

    tokens: list[str]
    token_types: list[int]          # llama.cpp: 1 = NORMAL, 3 = CONTROL, 4 = USER_DEFINED
    merges: list[str]
    pre: str                        # tokenizer.ggml.pre
    bos_id: int
    eos_id: int
    unk_id: int
    add_bos: bool
    add_eos: bool


def _pre_tokenizer_kind(spec: object) -> str | None:
    return spec.get("type") if isinstance(spec, dict) else None


def detect_pre_tokenizer(data: dict) -> str:
    """Map the HF pre_tokenizer to the llama.cpp `tokenizer.ggml.pre` value.

    SmolLM2 uses Sequence(Digits(individual_digits=true), ByteLevel(use_regex=true)),
    which llama.cpp implements as the dedicated "smollm" pre-tokenizer (digit split
    followed by the GPT-2 regex). A plain ByteLevel pre-tokenizer is "gpt-2".
    """
    pre = data.get("pre_tokenizer")
    if _pre_tokenizer_kind(pre) == "Sequence":
        parts = pre.get("pretokenizers") or []
        kinds = [_pre_tokenizer_kind(p) for p in parts]
        digits = parts[0] if len(parts) == 2 else {}
        byte_level = parts[1] if len(parts) == 2 else {}
        if (kinds == ["Digits", "ByteLevel"]
                and digits.get("individual_digits") is True
                and byte_level.get("use_regex", True)):
            return "smollm"
    elif _pre_tokenizer_kind(pre) == "ByteLevel" and pre.get("use_regex", True):
        return "gpt-2"
    raise SystemExit(
        "unsupported pre_tokenizer in tokenizer.json: only SmolLM2's "
        "Sequence(Digits(individual_digits=true), ByteLevel) and plain ByteLevel are supported"
    )


def _special_token_text(value: object) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return value["content"]
    return None


def load_bpe_tokenizer(tokenizer_json: Path, tokenizer_config: Path | None = None) -> BPETokenizer:
    """Read tokenizer.json (and tokenizer_config.json, if present) into GGUF vocabulary data."""
    data = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    model = data.get("model") or {}
    if model.get("type") != "BPE":
        raise SystemExit(f"{tokenizer_json}: model.type={model.get('type')!r}, expected 'BPE'")

    vocab: dict[str, int] = model.get("vocab") or {}
    if not vocab:
        raise SystemExit(f"{tokenizer_json}: empty model.vocab")
    n_vocab = max(vocab.values()) + 1
    tokens: list[str | None] = [None] * n_vocab
    for text, idx in vocab.items():
        if not 0 <= idx < n_vocab:
            raise SystemExit(f"{tokenizer_json}: token {text!r} has out-of-range id {idx}")
        if tokens[idx] is not None and tokens[idx] != text:
            raise SystemExit(f"{tokenizer_json}: duplicate id {idx}: {tokens[idx]!r} / {text!r}")
        tokens[idx] = text

    token_types = [int(TokenType.NORMAL)] * n_vocab
    added = data.get("added_tokens") or []
    for entry in sorted(added, key=lambda t: int(t["id"])):
        idx = int(entry["id"])
        text = entry["content"]
        if idx >= len(tokens):
            tokens.extend([None] * (idx + 1 - len(tokens)))
            token_types.extend([int(TokenType.NORMAL)] * (idx + 1 - len(token_types)))
        if tokens[idx] is not None and tokens[idx] != text:
            raise SystemExit(
                f"{tokenizer_json}: added token id {idx} is {text!r} but model.vocab has {tokens[idx]!r}"
            )
        tokens[idx] = text
        token_types[idx] = int(
            TokenType.CONTROL if entry.get("special", False) else TokenType.USER_DEFINED
        )

    missing = [i for i, t in enumerate(tokens) if t is None]
    if missing:
        raise SystemExit(f"{tokenizer_json}: {len(missing)} unused ids, first {missing[:5]}")

    merges: list[str] = []
    for m in model.get("merges") or []:
        merge = " ".join(m) if isinstance(m, (list, tuple)) else str(m)
        if " " not in merge.strip():
            raise SystemExit(f"{tokenizer_json}: malformed merge {m!r}")
        merges.append(merge)

    text_to_id = {t: i for i, t in enumerate(tokens) if t is not None}
    cfg: dict = {}
    if tokenizer_config is not None and tokenizer_config.is_file():
        cfg = json.loads(tokenizer_config.read_text(encoding="utf-8"))
    special: dict[str, int] = {}
    for name in ("bos", "eos", "unk"):
        text = _special_token_text(cfg.get(f"{name}_token"))
        if text is None:
            # SmolLM2: bos = eos = unk = <|endoftext|> = 0
            special[name] = 0
            continue
        if text not in text_to_id:
            raise SystemExit(f"{tokenizer_json}: {name} token {text!r} is not in the vocabulary")
        special[name] = text_to_id[text]

    return BPETokenizer(
        tokens=[t for t in tokens if t is not None],
        token_types=token_types,
        merges=merges,
        pre=detect_pre_tokenizer(data),
        bos_id=special["bos"],
        eos_id=special["eos"],
        unk_id=special["unk"],
        add_bos=bool(cfg.get("add_bos_token", False)),
        add_eos=bool(cfg.get("add_eos_token", False)),
    )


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



# ---------------------------------------------------------------------------
# hypercomplex (level >= 2) helpers
#
# Runtime layout of one hypercomplex channel: n = 2^level reals in interleaved
# order [re_0, im_0, re_1, im_1, ...] - the order the Python model uses for
# HyperLinear inputs and GyRoPE rotors. The checkpoint stores torch.complex64
# with a trailing hyper_dim axis, which maps onto it directly.
# ---------------------------------------------------------------------------

def _cd_conj_py(a: np.ndarray) -> np.ndarray:
    hd = a.shape[-1]
    if hd == 1:
        return np.conj(a)
    h = hd // 2
    return np.concatenate([_cd_conj_py(a[..., :h]), -a[..., h:]], axis=-1)


def _cd_mul_py(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cayley-Dickson product on arrays with a trailing hd complex axis.

    Must recurse through the halves: the lower-level product is again a CD product,
    not plain complex multiplication (that only coincides at level <= 2, and getting
    it wrong silently corrupts octonion tables).
    """
    hd = a.shape[-1]
    if hd == 1:
        return a * b
    h = hd // 2
    a1, a2 = a[..., :h], a[..., h:]
    b1, b2 = b[..., :h], b[..., h:]
    c1 = _cd_mul_py(a1, b1) - _cd_mul_py(_cd_conj_py(b2), a2)
    c2 = _cd_mul_py(b2, a1) + _cd_mul_py(a2, _cd_conj_py(b1))
    return np.concatenate([c1, c2], axis=-1)


@functools.lru_cache(maxsize=None)
def cd_table(level: int) -> np.ndarray:
    """T[p,q,r] with (a (x) b)_r = sum_pq T[p,q,r] a_p b_q, interleaved basis.

    Built vectorized: all n^2 basis pairs are multiplied in one batched call of the same
    recursive CD product used by tardits, then written out in the interleaved real basis.
    (Basis-pair-by-basis-pair or sign-composition builders were both slower or brittle at
    level 3+; the batched recursion is exact by construction and takes ~0.1 s at level 7.)
    """
    n = 2 ** level
    hd = n // 2
    A = np.zeros((n, hd), dtype=np.complex128)
    for p in range(n):
        A[p, p // 2] = 1.0 if p % 2 == 0 else 1j
    prod = _cd_mul_py(A[:, None, :], A[None, :, :])          # [n, n, hd]
    T = np.zeros((n, n, n), dtype=np.float64)
    for k in range(hd):
        T[:, :, 2*k]     = prod[:, :, k].real
        T[:, :, 2*k + 1] = prod[:, :, k].imag
    return T


def hc_interleaved(W: torch.Tensor) -> np.ndarray:
    """complex [..., hd] -> real [..., n] in interleaved order."""
    return np.stack([W.real.numpy(), W.imag.numpy()], axis=-1).reshape(*W.shape[:-1], 2*W.shape[-1])


def spread_hyperlinear(W: torch.Tensor, b: torch.Tensor, level: int) -> tuple[np.ndarray, np.ndarray]:
    """Real [out*n, in*n] matrix + [out*n] bias for a level >= 2 HyperLinear.

    The module computes y = cd_mul(x, W) (input on the left, weight on the right), so
        y[o,r] = sum_{i,p,q} x[i,p] W[o,i,q] T[p,q,r]
    with the CD table T[p,q,r]. The module's own spread matrix is exactly
        M[o*n+r, i*n+p] = sum_q W[o,i,q] T[p,q,r] = einsum("oiq,pqr->oipr")
    (verified against the module: 1.5e-6, and the old one-basis-at-a-time probe gave the
    same matrix, just O(n^2) forwards). Analytic here, so even level 7 costs ~1 s.

    W: [out, in, hd] complex, b: [out, hd] complex -> M: [out*n, in*n], bias [out*n].
    """
    n = 2 ** level
    wi = hc_interleaved(W).astype(np.float64)                 # [out, in, n] interleaved reals
    T = cd_table(level)                                       # [n, n, n] = [p,q,r]
    g = np.einsum("oiq,pqr->oipr", wi, T)                     # [out, in, p, r]
    M = g.transpose(0, 3, 1, 2).reshape(W.shape[0]*n, W.shape[1]*n)
    bias = hc_interleaved(b).reshape(-1).astype(np.float32)
    return M.astype(np.float32), bias


def permute_lm_head_hc(W: torch.Tensor, level: int) -> np.ndarray:
    """lm_head real [V, C*n] from the Python plane-major per-channel order to interleaved."""
    n = 2 ** level
    hd = n // 2
    C = W.shape[1] // n
    # python flatten order per channel: [re_0..re_{hd-1}, im_0..im_{hd-1}]
    # python order per channel: [re_0..re_{hd-1}, im_0..im_{hd-1}]
    # interleaved p: even = real comp p/2, odd = imag comp (p-1)/2
    def jmap(p: int) -> int:
        return p // 2 if p % 2 == 0 else hd + (p - 1) // 2
    cols = []
    for c in range(C):
        for p in range(n):
            cols.append(c*n + jmap(p))
    Wn = W.numpy()[:, cols]
    return Wn.astype(np.float32)


def convert_hyper_hc(sink: TensorSink, sd, cfg, arch: str) -> None:
    """Level >= 2 (both families): delegate to convert_hc.

    Kept as the call-site name; the implementation lives in convert_hc.py so the RAT and
    HyperFormer CD paths share one layout table instead of drifting apart.
    """
    from .convert_hc import convert_hc
    convert_hc(sink, sd, cfg, arch)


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

def write_metadata(writer: gguf.GGUFWriter, cfg, arch: str, tokens: list[str],
                   tokenizer: BPETokenizer | None = None) -> None:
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
    writer.add_uint32("tardits.vocab_size", len(tokens))
    writer.add_string("tardits.norm", str(cfg.norm))
    writer.add_bool("tardits.bidirectional", bool(cfg.bidirectional))
    writer.add_bool("tardits.gyrope", arch == "hyper")
    writer.add_string("tardits.storage", "interleaved-real" if level >= 2 else "split-re-im")
    writer.add_float32("tardits.dropout", float(cfg.dropout))
    writer.add_float32("tardits.norm_eps", 1.1920929e-7 if arch == "real" else 1e-6)
    if tokenizer is None:
        # char-level RWKV-style vocabulary (one token per character, no specials)
        writer.add_tokenizer_model("rwkv")
        writer.add_token_list(tokens)
        writer.add_token_types([TokenType.NORMAL] * len(tokens))
        return

    # GPT-2/ByteLevel BPE as required by llama.cpp's BPE loader (src/llama-vocab.cpp):
    # merges are mandatory, scores are optional (zeros), CONTROL marks added tokens.
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre(tokenizer.pre)
    writer.add_token_list(tokenizer.tokens)
    writer.add_token_types(tokenizer.token_types)
    writer.add_token_merges(tokenizer.merges)
    writer.add_token_scores([0.0] * len(tokenizer.tokens))
    writer.add_bos_token_id(tokenizer.bos_id)
    writer.add_eos_token_id(tokenizer.eos_id)
    writer.add_unk_token_id(tokenizer.unk_id)
    writer.add_add_bos_token(tokenizer.add_bos)
    writer.add_add_eos_token(tokenizer.add_eos)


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
    vocab_group = ap.add_mutually_exclusive_group(required=True)
    vocab_group.add_argument("--vocab", type=Path, help="char vocab file from training (RWKV tokenizer)")
    vocab_group.add_argument("--tokenizer-dir", type=Path,
                             help="directory containing tokenizer.json (+ tokenizer_config.json)")
    vocab_group.add_argument("--tokenizer-json", type=Path, help="path to a HuggingFace tokenizer.json")
    ap.add_argument("--arch", choices=("real", "hyper", "rat"), help="override arch inference")
    ap.add_argument("-o", "--out", type=Path, required=True)
    args = ap.parse_args(argv)

    sd, cfg = load_checkpoint(args.ckpt)
    arch = args.arch or infer_arch(sd)
    if args.config:
        check_yaml_config(cfg, args.config)

    tokenizer: BPETokenizer | None = None
    if args.vocab is not None:
        tokens = load_vocab(args.vocab, int(cfg.vocab_size))
    else:
        tokenizer_json = args.tokenizer_json
        if tokenizer_json is None:
            tokenizer_json = args.tokenizer_dir / "tokenizer.json"
        if not tokenizer_json.is_file():
            raise SystemExit(f"{tokenizer_json}: no such file")
        tokenizer_config = tokenizer_json.parent / "tokenizer_config.json"
        tokenizer = load_bpe_tokenizer(tokenizer_json, tokenizer_config)
        tokens = tokenizer.tokens
        if len(tokens) != int(cfg.vocab_size):
            raise SystemExit(
                f"{tokenizer_json}: tokenizer has {len(tokens)} tokens but the model has "
                f"vocab_size={cfg.vocab_size}; the checkpoint embedding would not match"
            )

    sink = TensorSink()
    if arch == "real":
        convert_real(sink, sd, cfg, arch)
    elif int(cfg.level) >= 2:
        convert_hyper_hc(sink, sd, cfg, arch)
    else:
        convert_hyper_or_rat(sink, sd, cfg, arch)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(args.out), "tardits-hyper" if arch == "hyper" else "tardits")
    write_metadata(writer, cfg, arch, tokens, tokenizer)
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
    if tokenizer is not None:
        info(f"tokenizer=gpt2 pre={tokenizer.pre} tokens={len(tokenizer.tokens)} "
             f"merges={len(tokenizer.merges)} bos/eos/unk={tokenizer.bos_id}/"
             f"{tokenizer.eos_id}/{tokenizer.unk_id} add_bos={tokenizer.add_bos} "
             f"add_eos={tokenizer.add_eos}")


if __name__ == "__main__":
    main()
