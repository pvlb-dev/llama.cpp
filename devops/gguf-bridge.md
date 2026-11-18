# GGUF bridge - format, converter, tensor mapping

How a TARDITS checkpoint becomes a GGUF file. The map is [`../AGENTS.md`](../AGENTS.md);
raw evidence behind this page: [`research/tardits-inventory.md`](research/tardits-inventory.md).
Runtime side: [`runtime.md`](runtime.md). Upstream's own recipe:
`docs/development/HOWTO-add-model.md`.

## What GGUF is, and what it is not

- A container: magic + version, typed metadata key/values, tensor infos, aligned tensor data.
  Version 3, default alignment 32 (`gguf-py/gguf/constants.py: GGUF_VERSION`, `GGUF_DEFAULT_ALIGNMENT`).
- `general.architecture` selects the loader branch in llama.cpp. A file whose arch llama.cpp
  does not know is still a valid GGUF - `gguf-dump` reads it, `llama-cli` refuses it.
- **Contract:** files we publish must stay readable by stock `gguf-dump` and stock tooling.
  So no `GGML_TYPE_C64`, no patched GGUF semantics - we store ordinary f32 tensors.
- Reference: <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md>.

## Why conversion comes first (M1)

The Python side can be finished without a line of C++: read the checkpoint, write the GGUF,
read it back, compare against the PyTorch tensors/logits. It also produces the artifacts the
C++ parity tests need. The C++ arch is phase 2.

Target order: **RAT level 1 first** (real checkpoints exist, all stock ops needed), then
**HyperFormer level 1**. `real` is only an optional plumbing smoke test - not a project goal.

```
examples/saved/<run>.pt  +  examples/configs/<arch>.yaml  +  <vocab>.txt
        |                                                          |
        +------------------ convert_tardits_to_gguf.py -----------+
                                   |
                        models/tardits/<name>.gguf   (gitignored)
```

The converter is `tardits2gguf/src/tardits2gguf/convert.py` in **our own uv project**
(`tardits2gguf/`); upstream's `convert_hf_to_gguf.py` and `conversion/` stay untouched (fork
discipline, see [`upstream.md`](upstream.md)). It uses `gguf` (the fork's editable
`./gguf-py`), `numpy` and `torch` (only to unpickle the checkpoint).

For tooling parity (quantize/save round-trip, `MODEL_TENSORS` checks) also register the arch
in `gguf-py/gguf/constants.py` (`MODEL_ARCH.TARDITS`, `MODEL_ARCH_NAMES`, `MODEL_TENSOR`
entries, `MODEL_TENSORS`) and mirror the tensor names in the C++ maps - the two tensor-name
maps must stay in sync (Python `TENSOR_NAMES` vs C++ `LLM_TENSOR_NAMES`/`LLM_TENSOR_INFOS`).

### Python environment (done 2026-11-11)

`tardits2gguf/` is a **standalone uv project** (Python 3.13). It is not part of the upstream
`pyproject.toml` on purpose: the upstream root project pins `requires-python >=3.10,<3.15`,
while tardits needs `>=3.13`, so `uv add tardits` there cannot resolve without editing an
upstream file. Our project has its own `pyproject.toml`, `uv.lock` and `.venv`.

```bash
cd tardits2gguf
export UV_CACHE_DIR="$PWD/../.uv-cache"          # sandbox: ~/.cache is read-only
export UV_PYTHON_INSTALL_DIR="$PWD/../.uv/python"
uv run python -m tardits2gguf.convert --help
```

Installed and verified: `tardits 0.3.0` (PyPI), `torch 2.15.0+cu132` (PyPI wheel; runs
CPU-only on this box - the `pytorch` CPU index did not resolve for >=2.13 in this
environment), `gguf 0.19.0` editable from `./gguf-py`, `pytest`, `pyyaml`.

Checkpoint compatibility was verified with it: PyPI tardits strict-loads the LinA RAT and
HyperFormer checkpoints (see [`lina.md`](lina.md)) - no need to install the LinA checkout or
write into it.

## Inputs: what the checkpoint does and does not contain

| Input | Where it comes from | Notes |
|---|---|---|
| weights | `torch.load(ckpt, weights_only=False)["model_state_dict"]` | trusted local files only (`weights_only=False` executes pickle) |
| model config | same file, key `config` (a pickled `ModelConfig`) | `arch` is **not** stored; infer from keys or pass `--arch` |
| arch/level | inferred (`gamma` -> rat, `rope.theta` -> hyper, `token_embedding_table` -> real) or `--arch` | level-1 `hyper` and `rat` share key names - keep the override |
| vocab | training `data.vocab_save_path` (raw `"".join(sorted(set(text)))`) | **not in the checkpoint**; e.g. LinA FineWeb 96 chars, Shakespeare 65 |

Real inputs today (paths in the read-only research tree, [`lina.md`](lina.md)):

```text
~/Projects/Deeps/LinA/.cache/rat2/rat_l1_45m_22k.pt          # 44.76M floats, 12L 512x64 b1024
~/Projects/Deeps/LinA/.cache/kaggle/rat22m11m-out/rat_l1_22m.pt
~/Projects/Deeps/LinA/.cache/kaggle/rat33-22-out/rat_l1_33m.pt
~/Projects/Deeps/LinA/.cache/kaggle/hyper-h8-out/hyper_11m_h8_lr5e4_dofix.pt
~/Projects/Deeps/LinA/experiments/configs/fineweb/*.yaml
~/Projects/Deeps/LinA/.cache/kaggle/prep-out/fineweb/vocab.txt   # ASCII-96
```
| dropout | YAML | training-only, no-op at inference; informational metadata |

Drops: persistent buffers `blocks.i.sa.tril` (real/hyper) and `blocks.i.sa.rope.t` (hyper
only); **RAT has no buffers at all**. Never renormalize `gamma`: the `gamma_max` cap is
trainer-side, so pre-cap checkpoints can exceed 1 - read the stored values, and audit the
checkpoint ([`lina.md`](lina.md)).

## Storage decision: split real/imag f32

Canonical: every `complex64` tensor becomes **two f32 GGUF tensors** named `<name>.real` and
`<name>.imag` (real f32 tensors stay single). Level 1 branches in the checkpoint
(`..._proj.linear.weight` vs `..._proj.weight` for level >= 2) are flattened by the converter to
the same GGUF names.

Why:

- every complex op becomes a small graph of stock ggml ops (see [`runtime.md`](runtime.md));
- weights stay ordinary f32 tensors - quantization/tooling/readers do not need a new type;
- no patching of ggml/gguf/backends (the rejected option C64 in the inventory).

Rejected alternatives: one interleaved `[...,2hd]` tensor per op (opaque to stock ops, quant
blocks mix re/im); pre-spread real matrices on disk for level >= 2 (n x bytes, 4-16x; useful as
an optional load-time expansion, not as the file format); a new `GGML_TYPE_C64` (touches gguf,
ggml, every backend, every tool).

Ordering rules (the most likely silent-divergence bug, inventory 4.1):

- on disk, split tensors follow the torch layout with ggml `ne0` = torch last axis:
  torch `[out,in,hd]` complex -> GGUF `[hd,in,out]` real tensors; level 1 `[out,in]` -> `[in,out]`.
  `gguf-py` reverses numpy shapes automatically when you pass a torch-ordered array.
- for **elementwise** hypercomplex ops the graph needs the interleaved real vector
  `r0,i0,r1,i1,...`: build it with `concat(real, imag)` views, or keep a small kernel that
  reads the two planes. GyRoPE rotors use the same interleaved convention.
- the LM head does not need interleaving: `logits = W_re @ x_re + W_im @ x_im`.

## Metadata schema

| Key | Type | Value |
|---|---|---|
| `general.architecture` | string | `tardits` (RAT/recurrent families), `tardits-hyper` (attention families) or `tesseract` (WereRAT: RAT trunk with teacher-borrowed E/head + real bridge, see [`wereat.md`](wereat.md)): the arch string selects the memory layout, so it is part of the format contract |
| `general.name` | string | `tardits-<arch>-l<level>-<C>x<L>` |
| `tardits.arch` | string | `real` / `hyper` / `rat` (must agree with the arch string: `hyper` -> `tardits-hyper`) |
| `tardits.level` | u32 | 0 for real, 1..4 for hypercomplex |
| `tardits.hyper_dim` | u32 | `2^(level-1)` (1 for real) - validation |
| `tardits.n_real_dims` | u32 | `2^level` (1 for real) - validation |
| `tardits.block_size` | u32 | training window; `n_ctx_train` |
| `tardits.n_embd`, `.n_head`, `.n_layer`, `.vocab_size` | u32 | from config / vocab |
| `tardits.norm` | string | `branch` (default) or `pre` - real only |
| `tardits.bidirectional` | bool | rat only, default false |
| `tardits.gyrope` | bool | hyper only, true |
| `tardits.storage` | string | `split-re-im` |
| `tardits.dropout` | f32 | informational |
| `tokenizer.ggml.model` | string | `rwkv` (greedy tokenizer, special ids unset) |
| `tokenizer.ggml.tokens` | [string] | one token per vocab char, sorted-ASCII order (96 FineWeb / 65 Shakespeare) |
| `tokenizer.ggml.token_type` | [u32] | NORMAL for all |

One arch (`tardits`) with a family switch, not three arch strings: the families share embedding,
norm and head code; the graph branches on `tardits.arch`. `n_ctx_train = block_size`.

## Level >= 2 (hypercomplex) tensor format

For `level >= 2` the converter writes **single real tensors** instead of `.real`/`.imag` plane
pairs. A channel holds n = 2^level reals in interleaved component order
(`[re_0, im_0, re_1, im_1, ...]` - the order the Python `HyperLinear` uses):

| checkpoint | GGUF | shape |
|---|---|---|
| `token_embedding.weight [V,C,hd]` | `token_embd.weight` | `[C*n,V]` interleaved per channel |
| `blocks.i.sa.{q,k,v,out}_proj.weight [out,in,hd]` | `blk.i.attn_{q,k,v,output}.weight` | real spread `[in*n, out*n]` |
| same `.bias` | `blk.i.attn_*.bias` | `[out*n]` |
| `blocks.i.sail.{w1,w2,w3}.*` | `blk.i.ffn_{gate,up,down}.*` | same spread rules |
| `blocks.i.sa.rope.theta` / `.axis_params` (hyper) | `blk.i.rope_theta.weight`, `blk.i.rope_axis.weight` | `[hs,H]`, `[n-1,hs,H]` (axis normalized) |
| `blocks.i.sa.gamma` (rat) | `blk.i.attn_gamma.weight` | `[n,hs_v,hs_k,H]`, interleaved per (v,k) pair |
| `blocks.i.ln1/ln2`, `ln_f` | `blk.i.attn_norm/ffn_norm`, `output_norm` | `[C]` |
| `lm_head.lin.weight` | `output.weight` | `[C*n,V]`, columns permuted to interleaved order |

The spread matrices are built analytically from the CD table (`M = einsum("oiq,pqr->oipr")`, which
is exactly the module's own `w_mat`), and the table itself is derived vectorized from tardits'
recursive product. `level` can be 1-7 (up to 128 real dims); `hyper_dim = 2^(level-1)`.
RAT levels 2-4 are not converted yet (M4b).

## Tokenizer

Two modes, selected at conversion time:

- **default (char-level):** `--vocab <file>` writes `tokenizer.ggml.model = "rwkv"` with one
  token per character (no BOS/EOS/UNK). This is what the shipped LinA checkpoints use.
- **BPE (`--tokenizer-dir <dir with tokenizer.json>` or `--tokenizer-json <path>`):** writes a
  GPT-2-style BPE that llama.cpp can load: `tokenizer.ggml.model = "gpt2"`,
  `tokenizer.ggml.pre` from the HF pre-tokenizer (`"smollm"` for SmolLM2's
  `Sequence(Digits(individual_digits=true), ByteLevel)`, `"gpt-2"` for plain ByteLevel),
  plus `.tokens`, `.token_type` (CONTROL for added/special tokens), `.merges`, `.scores`
  (zeros), bos/eos/unk ids and `add_bos_token/add_eos_token = false`.
  Verified by `tardits2gguf/tools/check_tokenizer.py`: 95/95 encode + 95/95 detokenize equal
  to the HF `tokenizers` reference (whitespace, newlines, punctuation, digits, unicode, code,
  edge cases), plus special-token probes. Char-level GGUFs regenerate byte-identically.

## Tensor names (checkpoint -> GGUF)

Storage rule: complex tensors become **two f32 tensors** named `<name>.real` / `<name>.imag`;
real tensors keep a single `<name>`. Everything is flattened to at most **2-D** where the
math allows (embeddings, weights, biases, gamma, rope params), so the C++ loader can use
plain `MUL_MAT` / `GET_ROWS` and views instead of 3-4-D gymnastics.

Plane layout: take the torch tensor's real (or imag) part as-is and keep its natural
row-major order; `gguf-py` reverses the numpy shape for ggml. Flattening rules:

| torch (plane) | numpy written | ggml `ne` | why |
|---|---|---|---|
| `[V, C, hd]` embedding | `[V, C*hd]` | `[C*hd, V]` | `GET_ROWS`; row order `c*hd + k` |
| `[out, in, hd]` weight | `[out, in*hd]` | `[in*hd, out]` | plane-wise linear; level 1 = `[in,out]` |
| `[out, hd]` bias | `[out*hd]` | `[out*hd]` | flatten components into the row |
| `[H, hs, hs, hd]` gamma | `[H, hs*hs*hd]` | `[hs*hs*hd, H]` | state reshape in the graph |
| `[H, hs, n-1]` rope axis | `[H, hs*(n-1)]` | `[hs*(n-1), H]` | normalized `u` at conversion |
| `[C, 1]` norm weight | `[C]` | `[C]` | squeeze |

RealGPT (optional smoke test only):

| checkpoint | GGUF | shape |
|---|---|---|
| `token_embedding_table.weight` | `token_embd.weight` | `[C,V]` |
| `blocks.i.sa.c_attn.weight` | `blk.i.attn_qkv.weight` | `[C,3C]` (q,k,v rows) |
| `blocks.i.sa.proj.weight/.bias` | `blk.i.attn_output.weight/.bias` | `[C,C]`, `[C]` |
| `blocks.i.ffwd.w/.v/.out_proj.weight` | `blk.i.ffn_gate/up/down.weight` | `[C,hidden]`, `[C,hidden]`, `[hidden,C]` |
| `blocks.i.ln1/ln2/ln_f.weight` | `blk.i.attn_norm/ffn_norm/output_norm.weight` | `[C]` |
| `lm_head.weight/.bias` | `output.weight/.bias` | `[C,V]`, `[V]` |

HyperFormer / RAT (split planes):

| checkpoint | GGUF names | shape |
|---|---|---|
| `token_embedding.weight` | `token_embd.weight.{real,imag}` | `[C*hd,V]` each |
| `blocks.i.sa.{q,k,v,out}_proj.linear.{weight,bias}` (lvl1) / `..._proj.{weight,bias}` (lvl>=2) | `blk.i.attn_{q,k,v}.{weight,bias}.{real,imag}`, `blk.i.attn_output.*` | `[in*hd,out]`, `[out*hd]` |
| `blocks.i.sail.{w1,w2,w3}.*` | `blk.i.ffn_{gate,up,down}.{weight,bias}.{real,imag}` (same rules) | |
| `blocks.i.sa.rope.theta` / `.axis_params` | `blk.i.rope_theta.weight`, `blk.i.rope_axis.weight` | `[hs,H]`, `[hs*(n-1),H]` (axis normalized on the host) |
| `blocks.i.sa.gamma` | `blk.i.attn_gamma.weight.{real,imag}` | `[hs*hs*hd,H]` |
| `blocks.i.ln1/ln2.weight`, `ln_f.weight` | `blk.i.attn_norm/ffn_norm/output_norm.weight` | `[C]` |
| `lm_head.lin.weight` | `output.weight` (real, no split) | `[C*2hd,V]`, **rows permuted to plane-major** |
| `blocks.i.sa.out_proj.*` (hyper only) | `blk.i.attn_output.weight` / `.bias` | real spread `[2C,2C]` / `[2C]`; `build_attn` applies it, input order `[d + 2*hs*h]` |
| `blocks.i.sa.tril`, `blocks.i.sa.rope.t` | not written | regenerate |

`lm_head` row permutation: the Python model flattens its complex features per channel as
`[re_0..re_{hd-1}, im_0..im_{hd-1}]` (channel-major), while the C++ graph builds
`concat(all_real, all_imag)` (plane-major). Both are the same real linear map, so the
converter permutes the rows once - no runtime cost, no custom op.

## Converter outline

```
1. load YAML (arch, level, model dims, norm, bidirectional) and checkpoint
2. read vocab file -> tokens; require len(tokens) == vocab_size
3. writer = GGUFWriter(out, "tardits"); write metadata (table above)
4. for each state_dict entry:
     - skip the drop-list (tril, rope.t); assert every remaining tensor is consumed
     - split complex -> .real/.imag; cast to f32 (complex64 components are f32)
     - apply the level branch for HyperLinear key names
     - write with gguf-py (numpy in torch order; shapes reversed by the writer)
5. gguf_writer.write_header_to_file / write_kv_data_to_file / write_tensors_to_file
6. self-check: reopen with gguf_reader, compare names/shapes/data against the split state_dict
```

Validation of the checkpoint itself: assert `n_embd % n_head == 0`, `hyper_dim`/`n_real_dims`
match `level`, `vocab_size == len(tokens)`, `gamma` untouched, arch in `{real, hyper, rat}`.

## Tokenizer

Char-level vocab, written raw to `vocab_save_path`; **the file's char order is the id order**
and the converter must not re-sort it:

| corpus | size | order |
|---|---|---|
| FineWeb | 96 | policy ASCII: ids 0..94 = `' '`..`'~'` in codepoint order, `'\n'` = **95** (`id = ord(c)-32`, newline special-cased) |
| Shakespeare | 65 | `sorted(set(text))`, `'\n'` = **0** |

No BOS/EOS/UNK/PAD; unseen characters raise in Python. The vocab file is external to the
checkpoint (LinA paths in [`lina.md`](lina.md)).

- First try `tokenizer.ggml.model = "rwkv"` (`LLAMA_VOCAB_TYPE_RWKV`) in `src/llama-vocab.cpp`):
  a greedy tokenizer with one token per char and no special-token handling. Smoke-test:
  `llama-tokenize` round trip for `\n`, space and a Shakespeare snippet; check the sampler is
  happy without an EOS id (length-limited generation).
- Alternatives if `rwkv` misbehaves: `tokenizer.ggml.model = "whitespace"` (BPE variant for
  literal whitespace tokens), or a new `llama_vocab_type` impl in `src/llama-vocab.cpp` if we
  need byte fallback. Set `tokenizer.ggml.eos_token_id` if a stop id is wanted (sampling uses it).
- Fallback: keep the tokens array for tooling/UI and implement char<->id natively in the
  `tardits` loader and our CLI prompt path. Do not silently map unknown chars to id 0.
- Android/chat use needs a byte-level vocab decision ([`state.md`](state.md) open question 2).

## Acceptance for M1

1. `gguf-dump` shows all metadata/tensors; no warnings.
2. Round-trip: reader reloads every tensor and matches the split/reordered state_dict
   (names/shapes/values bit-identical after the f32 split).
3. Converted files for RAT level 1 (44M run) and HyperFormer level 1 (11M run) exist in
   `models/tardits/` (gitignored) and re-read cleanly.
4. Golden logits from the **`step` path** are recorded next to each GGUF for M2 parity
   (f32 tolerance: expect ~1e-4 relative, not bit-exact; PyTorch complex GEMM order differs).
5. Tokenizer round trip for the full vocab; unknown char behaviour documented.
