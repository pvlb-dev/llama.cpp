# C++ runtime - the `tardits` arch in this fork

Phase 2+: make the fork load and run a `tardits` GGUF. The map is
[`../AGENTS.md`](../AGENTS.md); converter and tensor names are in [`gguf-bridge.md`](gguf-bridge.md);
model semantics in [`tardits.md`](tardits.md); C++ reading path in [`cxx.md`](cxx.md).
Upstream's canonical recipe: `docs/development/HOWTO-add-model.md` in the tree (verified
against commit `956591f`).

## Staging

- **M2 - RealGPT only** (level 0): registration, hparams/tensors, a Llama-shaped graph with
  branch norm, NeoX RoPE, biases. This is the C++ learning milestone.
- **M3 - HyperFormer** (levels 1-4): split planes, complex linear, HyperRMSNorm, GyRoPE,
  real attention on split channels, SAIL. Level >= 2 linears use a conversion/load-time spread
  matrix or a `cd_mul_mat` kernel later.
- **M4 - RAT**: recurrent state, decay-add, recall; chunked prefill.

One arch string (`tardits`), family switch from metadata - matches the converter.

## Registration recipe (this tree, not generic llama.cpp)

| File | Change |
|---|---|
| `src/llama-arch.h` | `LLM_ARCH_TARDITS` in `enum llm_arch`; new keys in `enum llm_kv` (`LLM_KV_TARDITS_ARCH`, `..._LEVEL`, `..._HYPER_DIM`, ...); new `enum llm_tensor` entries if the tensor names do not exist |
| `src/llama-arch.cpp` | `LLM_ARCH_NAMES[LLM_ARCH_TARDITS] = "tardits"`; `LLM_KV_NAMES`; `LLM_TENSOR_NAMES` / `LLM_TENSOR_INFOS` |
| `src/models/models.h` | `struct llama_model_tardits : llama_model_base` with `load_arch_hparams`, `load_arch_tensors`, `build_arch_graph` overrides |
| `src/models/tardits.cpp` | **new file** - hparams, tensors, graph (`src/models/*.cpp` is globbed, but re-run cmake after adding) |
| `src/llama-model.cpp` | `llama_model_mapping()` case; `llama_model_rope_type()` case (return `LLAMA_ROPE_TYPE_NEOX`; only RealGPT calls `build_rope`) |
| `src/llama-model-loader.cpp` | non-standard metadata loading (only if `ml.get_key(LLM_KV(arch)...)` is not enough) |
| `src/llama-model-saver.cpp` | add the arch to its switches (grep `LLM_ARCH_` for all mandatory lists) |
| `tests/` | register the parity test; `test-llama-archs` catches missing map/list entries |
| `ggml/` | only if a new op is needed (see below) |

Graph helpers available (`src/llama-graph.h`): `build_inp_embd`, `build_inp_pos`, `build_norm`,
`build_qkv`, `build_rope`, `build_attn`, `build_attn_inp_kv`, `build_lora_mm`, `build_ffn`,
`build_inp_out_ids`, `build_rs` (recurrent state I/O), `cb(...)` for debug names,
`res->t_logits` / `res->t_embd`. Copy `src/models/llama.cpp` as the skeleton; it is the smallest
complete example. **RAT must be listed in `llm_arch_is_recurrent()`** (`src/llama-arch.cpp`)
(or `llm_arch_is_hybrid()` for the mixed case) - otherwise the runtime allocates a KV cache
instead of recurrent state; state size comes from `n_embd_s()` in `src/llama-hparams.*`.

## RealGPT graph (M2)

```
inpL = build_inp_embd(tok_embd)
inp_pos = build_inp_pos(); inp_attn = build_attn_inp_kv()
for il in layers:
    cur = attn block:   (branch norm: norm AFTER the sublayer)
        [Qcur,Kcur,Vcur] = build_qkv(layer, inpL, n_embd_head, n_head, n_head, il)
        Qcur = build_rope(Qcur, inp_pos, il); Kcur = build_rope(Kcur, inp_pos, il)   // NEOX
        cur = build_attn(inp_attn, wo, wo_b, nullptr, Qcur, Kcur, Vcur, ..., 1/sqrt(hs), il)
        cur = build_norm(cur, attn_norm, NULL, LLM_NORM_RMS, il)      // ln1
        inpL = inpL + cur
    ffn block:
        cur = build_ffn(inpL, ffn_gate, NULL, NULL, ffn_up, NULL, NULL, ffn_down, NULL, NULL, SILU, ...)
        cur = build_norm(cur, ffn_norm, NULL, LLM_NORM_RMS, il)      // ln2
        inpL = inpL + cur
cur = build_norm(inpL, output_norm, NULL, LLM_NORM_RMS, -1)
logits = build_lora_mm(output, cur); if (output_b) logits += output_b
```

Pitfalls: `norm: pre` (metadata) swaps the norm/residual order; `f_norm_rms_eps` must be
`1.1920929e-7` for RealGPT, not the llama default `5e-6`; the LM head has a bias; the fused
`c_attn` is a contiguous q,k,v `attn_qkv` tensor (no permutation needed because we use NEOX).
`build_rope` uses `hparams.rope_type` - set it via `llama_model_rope_type()` and
`hparams.rope_freq_base = 10000`.

## Complex representation and ops (M3/M4)

Split planes: every complex tensor is two f32 tensors (`.real`, `.imag`). Per-element complex
multiply `(ar,ai)*(br,bi)` = `(ar*br - ai*bi, ar*bi + ai*br)` = 4 `ggml_mul` + 2 `ggml_add`/`ggml_sub`.
Use `ggml_concat` + `ggml_reshape`/views to build the interleaved real vector only where a
kernel needs it; keep plane-pair operations plane-wise otherwise.

| TARDITS op | Implementation |
|---|---|
| complex linear, level 1 | 4 real `ggml_mul_mat` (`Wr xr - Wi xi`, `Wi xr + Wr xi`) + bias; or one spread matrix from the converter |
| complex linear, level >= 2 | spread matrix `[out*n, in*n]` computed **once at load** (host, from the CD table) into an f32 tensor -> one `ggml_mul_mat`; memory n^2 (4x/16x/64x for lvl 2/3/4) |
| `cd_mul` elementwise, level >= 2 | one new `ggml_cd_mul` op (level in `op_params`); do not expand to 4^level stock ops at level 4 |
| `cd_conjugate` | sign flips folded into constants/weights where possible; otherwise trivial elementwise |
| HyperRMSNorm | stock `ggml_rms_norm(x_flat, weight_expanded/sqrt(2), eps=5e-7)` on the flattened token reals: `rms = rsqrt(2*mean(real^2)+1e-6)`, weight repeated per channel's `2*hd` reals |
| HyperLMHead | 2 real `ggml_mul_mat` (`W_re x_re + W_im x_im`), no bias |
| GyRoPE | load-time normalize `axis_params` to `u`; per position `phi = theta*t`, rotor `(cos phi, sin phi*u)` interleaved; identity at t=0; `cd_mul(x, rotor)` |
| HyperFormer attention | flatten per head to `2*hs*hd` real channels: scores are plain real dot products, scale `1/sqrt(2*hs*hd)`; KV cache stores k (post-GyRoPE) and v as plane tensors of that head size |
| SAIL | `w3(cd_mul(w1(x), w2(x)))` - hypercomplex product is the nonlinearity (no activation op) |
| RAT | `out_prod`-style ingestion `v (x) conj(k)`, state `S = cd_mul(S, gamma) + kv`, recall `sum_k cd_mul(S,q)`, `1/sqrt(n*hs)` scale |

### ggml op addition (only for `cd_mul`, levels 2-4)

`ggml.h` (`GGML_OP_CD_MUL` enum + `ggml_cd_mul` API), `ggml/src/ggml.c` (`op_func`/dispatch,
`ggml_op_name`/`symbol`), `ggml/src/ggml-cpu/ops.cpp` + the CPU dispatch table, `ggml-cpu`
`ggml_backend_cpu_supports_op` if needed, and a `test-backend-ops` case. GPU backends can fall
back to CPU for an unsupported op - do not implement CUDA/Metal/Vulkan versions in v1.
Levels 0-1 need **zero** new ops (see the inventory op table).

## RAT state in llama.cpp

Template: `src/llama-memory-recurrent.{h,cpp}` plus model files `src/models/rwkv7.cpp`,
`mamba2.cpp`, `qwen3next.cpp`, `delta-net-base.cpp` (recurrent / hybrid memory, per-sequence
state cells). RAT state per layer: `[H, hs, hs, hd]` complex = `[H,hs,hs,2*hd]` f32
(`2*H*hs*hs*hd` floats; for `rat.yaml` 2,352 floats/layer - tiny). Decode is one step; prefill
v1: unroll `T` recurrence steps inside the graph (`T <= block_size`, training window <= 128),
with the state carried in the recurrent memory cell; a fused scan kernel is a later optimization.
`GGML_MAX_DIMS = 4` - the 5-D-looking `v (x) conj(k)` must be built as `[hs_v, hs_k]` batched
over `B*H` via `ggml_out_prod`/3-D reshapes, not a 5-D tensor.

## Numerics and parity

- f32 everywhere (PyTorch complex64 components are f32; do not compute in f64).
- Expect ~1e-4 relative logit agreement, level 1; looser for levels 2-4. Never bit-exact:
  GEMM accumulation order differs.
- Golden dumps: PyTorch per-op tensors + end-to-end logits for fixed token ids (`.npy`), driven
  by a small script in `devops/` (torch env recipe in [`gguf-bridge.md`](gguf-bridge.md)).
- Tests: one C++ parity test reading the goldens, plus `tests/test-backend-ops` for `cd_mul`.
  Register it in `tests/CMakeLists.txt` (an upstream file - record it in the patch surface,
  [`upstream.md`](upstream.md)).
- Debug with `examples/eval-callback` (graph dump), `llama-cli -v`, `gguf-dump`, and
  `-DLLAMA_SANITIZE_ADDRESS=ON` / `-DLLAMA_SANITIZE_UNDEFINED=ON` for new kernels.

## Patch surface (keep it small and listed)

Upstream files we expect to touch: `src/llama-arch.{h,cpp}`, `src/models/models.h`,
`src/models/tardits.cpp` (new), `src/llama-model.cpp`, `src/llama-model-saver.cpp`,
`tests/CMakeLists.txt`, and (M3+) `ggml/**` for `cd_mul`. Everything else should be new files.
Review `git diff upstream/master --stat` before every push.
