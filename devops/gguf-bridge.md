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

```
examples/saved/<run>.pt  +  examples/configs/<arch>.yaml  +  <vocab>.txt
        |                                                          |
        +------------------ convert_tardits_to_gguf.py -----------+
                                   |
                        models/tardits/<name>.gguf   (gitignored)
```

The converter is a **new top-level file**, `convert_tardits_to_gguf.py`; upstream's
`convert_hf_to_gguf.py` and `conversion/` stay untouched (fork discipline, see
[`upstream.md`](upstream.md)). It uses `gguf-py` (import path `gguf-py/gguf`, run with
`PYTHONPATH=gguf-py`) and `numpy`; `torch` only to unpickle the checkpoint.

For tooling parity (quantize/save round-trip, `MODEL_TENSORS` checks) also register the arch
in `gguf-py/gguf/constants.py` (`MODEL_ARCH.TARDITS`, `MODEL_ARCH_NAMES`, `MODEL_TENSOR`
entries, `MODEL_TENSORS`) and mirror the tensor names in the C++ maps - the two tensor-name
maps must stay in sync (Python `TENSOR_NAMES` vs C++ `LLM_TENSOR_NAMES`/`LLM_TENSOR_INFOS`).

### The torch problem (known blocker)

`~/Projects/tardits` has no `.venv`; this box has no system torch. Conversion and golden-logit
tests need a torch env that must **not** be written into the tardits checkout (read-only rule).
Recipe that keeps everything in our workspace (**not yet run on this box** - treat the exact
flags as a starting point, verify before relying on it):

```bash
uv venv devops/.venv-tardits --python 3.13
uv pip install --python devops/.venv-tardits/bin/python torch numpy pyyaml
PYTHONPATH="$PWD/../tardits/src:gguf-py" devops/.venv-tardits/bin/python convert_tardits_to_gguf.py ...
```

Random-init checkpoints are enough for numeric parity - no training required
(`torch.manual_seed(0)`, save `{"model_state_dict", "config"}`, dump logits for fixed ids).

## Inputs: what the checkpoint does and does not contain

| Input | Where it comes from | Notes |
|---|---|---|
| weights | `torch.load(ckpt, weights_only=False)["model_state_dict"]` | trusted local files only (`weights_only=False` executes pickle) |
| model config | same file, key `config` (a pickled `ModelConfig`) | `arch` is **not** stored; pass `--arch` or read the YAML |
| arch/level | YAML (`model.arch`, `model.level`) or `--arch`/`--level` | level-1 `hyper` and `rat` share key names - arch must be explicit |
| vocab | training `data.vocab_save_path` (raw `"".join(sorted(set(text)))`) | **not in the checkpoint**; sorted-ASCII order, may start with `\n` |
| dropout | YAML | training-only, no-op at inference; informational metadata |

Drops: persistent buffers `blocks.i.sa.tril` (all families) and `blocks.i.sa.rope.t`
(hyper only); RAT has no buffers. Never renormalize `gamma` - checkpoints are already capped
(`gamma_max`) at save time.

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
| `general.architecture` | string | `tardits` |
| `general.name` | string | `tardits-<arch>-l<level>-<C>x<L>` |
| `tardits.arch` | string | `real` / `hyper` / `rat` |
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
| `tokenizer.ggml.tokens` | [string] | 65 single-char tokens, sorted-ASCII order |
| `tokenizer.ggml.token_type` | [u32] | NORMAL for all |

One arch (`tardits`) with a family switch, not three arch strings: the families share embedding,
norm and head code; the graph branches on `tardits.arch`. `n_ctx_train = block_size`.

## Tensor names (checkpoint -> GGUF)

RealGPT (plain f32):

| checkpoint | GGUF | shape |
|---|---|---|
| `token_embedding_table.weight` | `token_embd.weight` | `[C,V]` |
| `blocks.i.sa.c_attn.weight` | `blk.i.attn_qkv.weight` | `[C,3C]` (contiguous q,k,v rows) |
| `blocks.i.sa.proj.weight/.bias` | `blk.i.attn_output.weight/.bias` | `[C,C]`, `[C]` |
| `blocks.i.ffwd.w.weight` / `.v.weight` / `.out_proj.weight` | `blk.i.ffn_gate.weight` / `ffn_up.weight` / `ffn_down.weight` | `[C,hidden]`, `[C,hidden]`, `[hidden,C]` |
| `blocks.i.ln1.weight` / `ln2.weight` / `ln_f.weight` | `blk.i.attn_norm.weight` / `ffn_norm.weight` / `output_norm.weight` | `[C]` |
| `lm_head.weight/.bias` | `output.weight/.bias` | `[C,V]`, `[V]` |

HyperFormer / RAT (split complex; `hd = 2^(level-1)`, `n = 2^level`):

| checkpoint | GGUF (+`.real`, `.imag`) | shape each |
|---|---|---|
| `token_embedding.weight [V,C,hd]` | `token_embd.weight` | `[C*hd,V]` |
| `blocks.i.sa.{q,k,v,out}_proj[...].{weight,bias}` | `blk.i.attn_{q,k,v}.{weight,bias}`, `blk.i.attn_output.*` | lvl1 `[C,C]`/`[C]`; lvl>=2 `[hd,in,out]`/`[hd,out]` |
| `blocks.i.sail.{w1,w2,w3}.*` | `blk.i.ffn_gate/ffn_up/ffn_down.*` | same rules |
| `blocks.i.sa.rope.theta` | `blk.i.rope_theta` | `[hs,H]` |
| `blocks.i.sa.rope.axis_params [H,hs,n-1]` | `blk.i.rope_axis` | store **normalized** `u`, shape `[n-1,hs,H]` |
| `blocks.i.sa.gamma [1,H,1,hs,hs,hd]` | `blk.i.attn_gamma` | `[hd,hs,hs,H]` (4-D, all inside `GGML_MAX_DIMS`) |
| `blocks.i.ln1.weight` / `ln2` / `ln_f` `[C,1]` | `blk.i.attn_norm.weight` / `ffn_norm.weight` / `output_norm.weight` | `[C]` |
| `lm_head.lin.weight [V,C*n]` | `output.weight` | `[C*hd,V]` per plane (split per channel) |
| `blocks.i.sa.tril`, `blocks.i.sa.rope.t` | not written | regenerate |

The graph-side semantics that make these names work (branch norm, NeoX RoPE, bias adds,
HyperRMSNorm eps) are in [`runtime.md`](runtime.md); do not change a name without changing
both sides.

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

Char-level vocab: `chars = sorted(set(text))`, written raw to `vocab_save_path`. Shakespeare
gives `vocab_size = 65`, id 0 = `\n`, 1 = space, ..., 64 = `z`; no BOS/EOS/UNK/PAD; unseen
characters raise in Python.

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

1. `gguf-dump models/tardits/<name>.gguf` shows all metadata/tensors; no warnings.
2. Round-trip: reader reloads every tensor and matches the split state_dict (names/shapes/values).
3. Stock `llama.cpp` tooling reads the metadata (arch unknown is expected until M2).
4. PyTorch logits for fixed token ids == C++ logits after M2 within the documented tolerance
   (f32: expect ~1e-4 relative, not bit-exact; PyTorch complex GEMM ordering differs).
5. Tokenizer round trip for the full vocab; unknown char behaviour documented.
