"""WereRAT / Tesseract checkpoint -> GGUF, arch ``tesseract``.

The model is a plain TARDITS level-1 RAT trunk (768 complex, 9 layers) with the frozen
SmolLM2-135M token embedding ``E`` (49152 x 576) and its tied head bolted on, plus a real
bridge pair:

    tokens -> E -> in_proj (576 -> 1536, bias) -> real-to-complex -> RAT trunk
           -> ln_f -> complex-to-real -> out_proj (1536 -> 576, no bias) -> tied E head

``hijack_config.loss.target == "post_norm"`` means the readout predicts the already-normed
head input, so the teacher ``out_norm`` is not applied (``tardits.head_norm = false``).

Bridges stay explicit in the GGUF (no folding): E is stored once as ``token_embd.weight``
and reused for the tied head, in_proj/out_proj are small [1536,576] matrices.

    uv run --with transformers python -m tardits2gguf.convert_wereat \
        --ckpt ../models/wereat/tessa-step31500-infer.pt \
        --tokenizer-dir ../build/tokenizers/smollm2 \
        -o ../models/wereat/tessa-step31500.gguf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import gguf
from gguf.constants import TokenType

from .convert import TensorSink, BPETokenizer, load_bpe_tokenizer


# Tesseract chat format: SmolLM2 ChatML with the object-oriented roles
# "other" (the conversation partner) and "self" (Tessa), no system prompt.
# The role names are ordinary text tokens; only <|im_start|>/<|im_end|> are special.
CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'self' or message['role'] == 'assistant' %}"
    "{{ '<|im_start|>self\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{% elif message['role'] == 'other' or message['role'] == 'user' %}"
    "{{ '<|im_start|>other\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>self\\n' }}{% endif %}"
)

PROJS = (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("out_proj", "attn_output"))
SAIL = (("w1", "ffn_gate"), ("w2", "ffn_up"), ("w3", "ffn_down"))


def load_teacher_embedding(teacher_id: str, dtype: str = "float32") -> np.ndarray:
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(teacher_id, dtype=dtype)
    model.eval()
    E = model.get_input_embeddings().weight.detach().float().numpy()
    return E


def write_number(writer: gguf.GGUFWriter, key: str, value) -> None:
    if isinstance(value, bool):
        writer.add_bool(key, value)
    elif isinstance(value, int):
        writer.add_uint32(key, value)
    elif isinstance(value, float):
        writer.add_float32(key, value)
    else:
        writer.add_string(key, str(value))


def write_tokenizer(writer: gguf.GGUFWriter, tok: BPETokenizer) -> None:
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre(tok.pre)
    writer.add_chat_template(CHAT_TEMPLATE)
    writer.add_token_list(tok.tokens)
    writer.add_token_types(tok.token_types)
    writer.add_token_merges(tok.merges)
    writer.add_token_scores([0.0] * len(tok.tokens))
    writer.add_bos_token_id(tok.bos_id)
    writer.add_eos_token_id(tok.eos_id)
    writer.add_unk_token_id(tok.unk_id)
    writer.add_add_bos_token(tok.add_bos)
    writer.add_add_eos_token(tok.add_eos)


def convert(ckpt_path: Path, out_path: Path, tokenizer_dir: Path | None,
            tokenizer_json: Path | None, teacher_embd: Path | None,
            teacher_id: str) -> None:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    if "hijack_config" in ck:
        # base / inference-export format: config + fresh teacher weights from HF
        hc = ck["hijack_config"]
        mcfg = hc["model"]
        teacher_meta = ck.get("teacher", {})
        loss_cfg = hc.get("loss", {})
        teacher_emb = None
        teacher_source = teacher_id
    else:
        # SFT format (tessa-v2): full config under "config", trained E/H under "teacher_tensors"
        hc = ck["config"]
        mcfg = hc["model"]
        teacher_meta = ck.get("base", {})
        loss_cfg = hc.get("loss", {})
        tt = ck.get("teacher_tensors")
        if tt is None:
            raise SystemExit(f"{ckpt_path}: no hijack_config and no teacher_tensors")
        teacher_emb = tt["embedding"].float().numpy()
        teacher_source = "checkpoint:teacher_tensors.embedding"

    level, C, H, L = int(mcfg["level"]), int(mcfg["n_embd"]), int(mcfg["n_head"]), int(mcfg["n_layer"])
    block = int(mcfg["block_size"])
    hs = C // H
    hd = 2 ** (level - 1)
    assert level == 1, "the real bridge is only defined for level 1"
    assert mcfg["adapter"] == "real"

    # post_norm -> no teacher out_norm (the base was trained with target=post_norm)
    head_norm = loss_cfg.get("target", "post_norm") == "pre_norm"
    teacher_eps = float(teacher_meta.get("norm_eps", 1e-5) or 1e-5)

    if teacher_emb is not None:
        E = teacher_emb.astype(np.float32)
    elif teacher_embd is not None:
        E = np.load(teacher_embd).astype(np.float32)
    else:
        E = load_teacher_embedding(teacher_id)
    V, d_teacher = E.shape

    sink = TensorSink()
    # frozen teacher embedding, reused for the tied head (ggml ne = {d, V})
    sink.add("token_embd.weight", E)
    # real bridge pair (no bias on the readout)
    sink.add("bridge_in.weight", sd["bridges.in_proj.weight"].numpy())    # [2C, d]
    sink.add("bridge_in.bias", sd["bridges.in_proj.bias"].numpy())        # [2C]
    W_out = sd["bridges.out_proj.weight"].numpy()                         # [d, 2C]
    # complex_to_real() interleaves pairs; the graph hands over plane-major [real C, imag C]
    perm = np.concatenate([np.arange(0, 2 * C, 2), np.arange(1, 2 * C, 2)])
    sink.add("bridge_out.weight", W_out[:, perm])

    for i in range(L):
        for ck_suffix, gguf_name in PROJS:
            W = sd[f"blocks.{i}.sa.{ck_suffix}.linear.weight"]
            b = sd[f"blocks.{i}.sa.{ck_suffix}.linear.bias"]
            sink.add(f"blk.{i}.{gguf_name}.weight.real", W.real.numpy())
            sink.add(f"blk.{i}.{gguf_name}.weight.imag", W.imag.numpy())
            sink.add(f"blk.{i}.{gguf_name}.bias.real", b.real.numpy())
            sink.add(f"blk.{i}.{gguf_name}.bias.imag", b.imag.numpy())
        for ck_suffix, gguf_name in SAIL:
            W = sd[f"blocks.{i}.sail.{ck_suffix}.linear.weight"]
            b = sd[f"blocks.{i}.sail.{ck_suffix}.linear.bias"]
            sink.add(f"blk.{i}.{gguf_name}.weight.real", W.real.numpy())
            sink.add(f"blk.{i}.{gguf_name}.weight.imag", W.imag.numpy())
            sink.add(f"blk.{i}.{gguf_name}.bias.real", b.real.numpy())
            sink.add(f"blk.{i}.{gguf_name}.bias.imag", b.imag.numpy())
        for ck_suffix, gguf_name in (("ln1", "attn_norm"), ("ln2", "ffn_norm")):
            sink.add(f"blk.{i}.{gguf_name}.weight",
                     sd[f"blocks.{i}.{ck_suffix}.weight"].reshape(C).numpy())
        gamma = sd[f"blocks.{i}.sa.gamma"].reshape(H, hs * hs * hd)
        sink.add(f"blk.{i}.attn_gamma.weight.real", gamma.real.numpy())
        sink.add(f"blk.{i}.attn_gamma.weight.imag", gamma.imag.numpy())
    sink.add("output_norm.weight", sd["ln_f.weight"].reshape(C).numpy())

    if tokenizer_dir is not None:
        tj = tokenizer_dir / "tokenizer.json"
        tc = tokenizer_dir / "tokenizer_config.json"
        tok = load_bpe_tokenizer(tj, tc if tc.exists() else None)
    else:
        tok = load_bpe_tokenizer(tokenizer_json)
    assert len(tok.tokens) == V, f"tokenizer vocab {len(tok.tokens)} != teacher E rows {V}"
    assert len(tok.tokens) == int(teacher_meta.get("vocab_size", V))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(out_path), "tesseract")
    writer.add_string("general.name", f"tesseract-wereat-l{level}-{C}x{L}")
    writer.add_uint32("tesseract.context_length", block)
    writer.add_uint32("tesseract.embedding_length", C)
    writer.add_uint32("tesseract.block_count", L)
    writer.add_uint32("tesseract.attention.head_count", H)
    writer.add_uint32("tesseract.attention.head_count_kv", H)
    writer.add_float32("tesseract.attention.layer_norm_rms_epsilon", 1e-6)

    # the trunk is a TARDITS RAT; keep using the tardits.* keys our loader reads
    tardits_kv: dict[str, object] = {
        "tardits.arch": "rat",
        "tardits.level": level,
        "tardits.hyper_dim": hd,
        "tardits.n_real_dims": 2 ** level,
        "tardits.block_size": block,
        "tardits.n_embd": C,
        "tardits.n_head": H,
        "tardits.n_layer": L,
        "tardits.vocab_size": V,
        "tardits.norm": str(mcfg.get("norm", "branch")),
        "tardits.bidirectional": bool(mcfg.get("bidirectional", False)),
        "tardits.gyrope": False,
        "tardits.storage": "split-re-im",
        "tardits.dropout": float(mcfg.get("dropout", 0.0)),
        "tardits.norm_eps": 1e-6,
        "tardits.bridge": "real",
        "tardits.teacher_d": int(d_teacher),
        "tardits.teacher_vocab": V,
        "tardits.teacher_id": str(teacher_source),
        "tardits.head_norm": bool(head_norm),
        "tardits.teacher_norm_eps": teacher_eps,
    }
    for key, value in tardits_kv.items():
        write_number(writer, key, value)

    write_tokenizer(writer, tok)
    for name, arr in sink.expected.items():
        writer.add_tensor(name, arr)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {out_path} (arch=tesseract, {L}L, {C} complex, {H} heads, "
          f"E from {teacher_source} d={d_teacher}, head_norm={head_norm})")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Convert a WereRAT/Tesseract hijack checkpoint to GGUF")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, default=Path("../build/tokenizers/smollm2"))
    ap.add_argument("--tokenizer-json", type=Path)
    ap.add_argument("--teacher-id", default="HuggingFaceTB/SmolLM2-135M")
    ap.add_argument("--teacher-embd", type=Path, default=None,
                    help="optional .npy [vocab, d] of the teacher embedding (skips transformers)")
    ap.add_argument("-o", "--out", type=Path, required=True)
    args = ap.parse_args(argv)
    convert(args.ckpt, args.out, args.tokenizer_dir, args.tokenizer_json,
            args.teacher_embd, args.teacher_id)


if __name__ == "__main__":
    main()
