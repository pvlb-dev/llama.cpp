# C++ runtime - the `tardits` arch in this fork

Phase 2+: make the fork load and run a `tardits` GGUF. The map is
[`../AGENTS.md`](../AGENTS.md); converter and tensor names are in [`gguf-bridge.md`](gguf-bridge.md);
model semantics in [`tardits.md`](tardits.md); C++ reading path in [`cxx.md`](cxx.md).
Upstream's canonical recipe: `docs/development/HOWTO-add-model.md` in the tree (verified
against commit `956591f`).

## Staging

- **M2 - RAT level 1** (recommended first): registration, recurrent memory, complex-pair
  linears, `v (x) conj(k)`, decay update, recall, SAIL, branch norm, real LM head. No
  attention/rope machinery at level 1; all stock ops. Real checkpoints exist ([`lina.md`](lina.md)).
- **M3 - HyperFormer level 1**: split planes, complex linear, HyperRMSNorm, GyRoPE,
  real-channel attention with a KV cache, SAIL.
- **M4 - levels 2-4**: one `ggml_cd_mul` op + load-time spread matrices; level 4 stays on the
  exact recurrence.
- `real` (level 0): only if a 1-hour plumbing smoke test is wanted - optional, not a goal.

One arch string (`tardits`), family switch from metadata - matches the converter.

## Registration recipe (this tree, not generic llama.cpp)

| File | Change |
|---|---|
| `src/llama-arch.h` | `LLM_ARCH_TARDITS` in `enum llm_arch`; new keys in `enum llm_kv` (`LLM_KV_TARDITS_ARCH`, `..._LEVEL`, `..._HYPER_DIM`, ...); new `enum llm_tensor` entries if the tensor names do not exist |
| `src/llama-arch.cpp` | `LLM_ARCH_NAMES[LLM_ARCH_TARDITS] = "tardits"`; `LLM_KV_NAMES`; `LLM_TENSOR_NAMES` / `LLM_TENSOR_INFOS` |
| `src/models/models.h` | `struct llama_model_tardits : llama_model_base` with `load_arch_hparams`, `load_arch_tensors`, `build_arch_graph` overrides |
| `src/models/tardits.cpp` | **new file** - hparams, tensors, graph (`src/models/*.cpp` is globbed, but re-run cmake after adding) |
| `src/llama-model.cpp` | `llama_model_mapping()` case; `llm_arch_is_recurrent()`/`llm_arch_is_hybrid()` in `src/llama-arch.cpp` for RAT; `llama_model_rope_type()` only if a family uses stock rope (level-1 RAT/hyper do not) |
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

## RAT level-1 graph (M2)

```
inpL = build_inp_embd(tok_embd.real / .imag)          # two plane tensors [C, T]
per layer:
  q/k/v planes = 4 MUL_MAT per complex linear (Wr xr - Wi xi, Wi xr + Wr xi) + bias
  kv = v (x) conj(k)                                  # complex outer product, batches B*H
  S = cd_mul(S, gamma) + kv                           # gamma planes [hs*hs, H]; state in recurrent memory
  out = sum_k cd_mul(S, q) * 1/sqrt(2*hs)             # complex matmul over the key axis
  out planes = complex out_proj (4 MUL_MAT) + bias
  out = build_norm(out, attn_norm, NULL, LLM_NORM_RMS, il)   # branch norm: norm AFTER sublayer
  inpL = inpL + out
  sail: g = w1(x) (x) w2(x) -> w3(g), branch norm, residual
cur = build_norm(inpL, output_norm, ...)
logits = W_re @ [x_re;x_im]_permuted + ...  (output.weight rows are plane-major)
```

State: register the arch in `llm_arch_is_recurrent()`; `n_embd_s()` = `2*H*hs*hs` floats per
layer (RAT level 1), allocated by `llama-memory-recurrent` and exposed with `build_rs`.
Decode = one step; prefill v1 = unroll `T` steps in the graph (`T <= block_size`), a fused
scan op is a later optimization. Never import the training scan or chunk-size heuristics.

## HyperFormer level-1 graph (M3)

```
embedding -> [x_real, x_imag] planes
per layer:
  attn: 4 complex linears (q,k,v,out) with plane ops; GyRoPE on q/k:
        rotor = (cos(theta*t), sin(theta*t)*u)  (u normalized at load), identity at t=0
        q,k = complex rotation (4 MUL + 2 ADD) - NOT stock rope
  flatten each head to 2*hs real channels, scores = real dot / sqrt(2*hs), causal mask,
  softmax (real), values = complex matmul (2 MUL_MAT), out_proj complex
  branch norm + residual
  SAIL: w3(cd_mul(w1(x), w2(x)))  (3 complex linears, no activation)
final HyperRMSNorm -> real LM head (W_re @ x_re + W_im @ x_im)
```

KV cache: the Python model has none; the C++ port adds one (post-GyRoPE k, v planes) - use the
standard attention cache path. Stock rope helpers are not used.

## Optional real smoke test

If the toolchain needs a trivial end-to-end check before complex work: RealGPT with
`norm: pre` is a pre-norm transformer with biases; its graph is the stock llama block with the
norm/residual order swapped for `branch`, `f_norm_rms_eps = 1.19e-7`, and `output.bias`.
Keep it a sanity test, not a deliverable.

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

Verified patch surface (updated from the M2b study - [`research/m2-notes.md`](research/m2-notes.md)):

- `src/llama-arch.{h,cpp}`: `LLM_ARCH_TARDITS`, name/tensor maps; M2b adds
  `llm_arch_is_recurrent()` -> true and `llm_arch_supports_save()` -> false (do **not** patch
  the saver: the generic saver cannot emit `tardits.arch/level/hyper_dim`).
- `src/models/models.h`, `src/models/tardits.cpp` (new), `src/llama-model.cpp` (factory + rope
  type): done in M2a.
- `tests/test-llama-archs.cpp`: exclude the arch via `arch_supported()` until it has a fixture
  - the test auto-enumerates every enum and otherwise goes red on our missing keys.
- state size: reuse `hparams.ssm_d_inner`/`ssm_d_state` so `n_embd_s()` is derived and
  `llama-hparams.*` is **not** touched (option A in the notes). Option B adds a field there.
- `tests/CMakeLists.txt` for our parity test; (M3+) `ggml/**` only if a new op is needed.

Everything else should be new files. Review `git diff upstream/master --stat` before every push.

## M2a status (2026-11-11) - what is in the tree

- `src/llama-arch.{h,cpp}`: `LLM_ARCH_TARDITS`, name map, three tensor-name enums
  (`attn_gamma`, `rope_theta`, `rope_axis`; the split planes reuse the standard enums with
  `weight.real` / `weight.imag` suffixes).
- `src/models/tardits.cpp`: hparams/tensors loader (plane pairs, flattened 2-D tensors),
  graph for **single-token, zero-state** decode; `src/models/models.h` declaration and
  `llama-model.cpp` factory + rope-type (`NONE`) cases.
- `tardits2gguf/tools/tardits_parity.cpp`: links `libllama`, decodes one token id, prints the
  max-abs diff against a raw f32 golden. Verified: `max_abs_diff=3.8e-06`, argmax identical.
- Debug switches (temporary, remove once state works): `TARDITS_STAGE=<n>` limit layers,
  `TARDITS_SKIP_ATTN` / `TARDITS_SKIP_SAIL` bisect the block, `TARDITS_USE_STATE` selects the
  general (still unvalidated) outer-product/decay path.
- Known gaps, all M2b: graph asserts `n_tokens == 1` (no prefill yet, so `llama-cli` on a
  normal prompt aborts), recurrent memory not wired, `test-llama-archs` has no case for the new
  arch (`llm_arch_all()` generator returns "(unknown)" for it).
- Numeric layout that did work: split planes, flattened weights `[in,out]`, `HyperRMSNorm` as
  stock `rms_norm` on the concatenated 2C reals with `weight/sqrt(2)`, eps `5e-7`, plane-major
  row order for `output.weight`.

## M2b status (2026-11-11) - recurrent RAT is running

- `llm_arch_is_recurrent()` -> true for `LLM_ARCH_TARDITS`; state size is derived by
  `n_embd_s()` from `ssm_d_inner = n_head`, `ssm_d_state = 2*hs*hs*hd`, so no
  `llama-hparams.*` patch. No save support (`llama_arch_supports_save()` -> false).
- The recurrence is **one fused op**, `ggml_tardits_scan` (CPU f32, ggml-cpu), not a graph
  unroll: a per-token graph hit the `8*n_tensors` node budget on prefill. The op takes the
  batched `kv`/`q` planes, `gamma` and the read state, and returns `out_r | out_i | new_state`
  in one tensor (the RWKV WKV7 pattern). Touched: `ggml/include/ggml.h`, `ggml/src/ggml.c`,
  `ggml/src/ggml-cpu/{ops.h,ops.cpp,ggml-cpu.c}`.
- State row layout: `p*(hs*hs) + v*hs + k` (real heads first, then imag), matching the GGUF
  `attn_gamma` planes without a transpose. `n_embd_s = 2*H*hs*hs` (8192 f32 for 512x64).
- Verified: token-52 single-step 3.8e-6; 44-token prefill 3.3e-6 for one ubatch and for
  `n_ubatch=16`; greedy-8 `[0, 52, 72, 69, 0, 83, 84, 65]` identical across 8 separate
  `llama_decode` calls (state write/read works); `llama-completion -p "The quick brown fox"`
  generates text. `llama-tokenize` round-trips the char vocab.
- Harnesses: `tardits2gguf/tools/tardits_parity.cpp` (one token),
  `tardits2gguf/tools/tardits_prefill.cpp` (prefill + greedy, `n_ubatch` argument).
- Remaining limits: single sequence (`n_seqs == 1` assert), no `test-backend-ops` entry for the
  new op, GPU backends fall back to CPU (fine for v1). For M3 the arch flips from
  `llm_arch_is_recurrent` to `llm_arch_is_hybrid` with per-layer `is_recr_impl` (HyperFormer
  layers are attention, RAT layers recurrent) - the bulk fill happens before
  `load_arch_hparams`, so `tardits.cpp` can override it after the fact.

## M3 status (2026-11-11) - HyperFormer is running

- **Two arch strings, one model class.** `tardits` stays recurrent (RAT); `tardits-hyper` is
  the attention family (HyperFormer). Hybrid memory was tried first and is the wrong tool here:
  `build_inp_mem_hybrid()` builds both sub-inputs, and for a uniform file the unused half crashes
  in `set_input` (tensor not in graph). Genuine mixed-layer models can use hybrid later; the
  shipped families select layer type per file via `hparams.is_recr_impl`.
- **Conversion-time fold.** `build_attn` applies the output projection itself, so the complex
  `out_proj` is folded into one real `2C x 2C` matrix (and `2C` bias) by
  `tardits2gguf/convert.py:spread_out_proj`. Input order is the llama.cpp attention output
  `[d + 2*hs*h]` (d<hs real, d>=hs imag of channel `h*hs + d%hs`); rows are plane-major.
- **GyRoPE** (stock ops): `phi = theta * pos` (repeats to `{hs,H,T}`), rotor
  `(cos(phi), sin(phi)*u)`, applied as a complex rotation on q and k before the head flatten.
  Positions come from `build_inp_pos()` and are cast to f32; at pos 0 the rotor is identity.
- **Attention:** q/k/v planes are flattened to `{2hs, H, T}` and fed to `build_attn` (KV cache,
  `kq_scale = 1/sqrt(2*hs)` = `1/sqrt(2^level * head_size)`). For parity the harness uses
  `type_k/type_v = F32` and flash attention off (`v_trans` on); the default F16 cache is fine for
  generation. `hparams.n_embd_head_k/v_full = 2*hs` makes the cache size match.
- **Limits:** `n_seqs == 1` only for the recurrent path (`tardits`); hyper follows the standard
  KV-cache batching. No `test-backend-ops` case for `ggml_tardits_scan` yet.
- **Regression fixture:** `tardits2gguf/tools/check_parity.sh` runs the four numeric checks
  (single-step + prefill-44 for both families) against the goldens, tolerance configurable.

## M4a status (2026-11-11) - HyperFormer levels 2-4 (quaternion/octonion/sedenion)

- **Layout.** For level >= 2 a channel carries n = 2^level reals, interleaved per channel
  (`[re_0, im_0, re_1, im_1, ...]`, the order Python's HyperLinear uses). Activations are one
  real tensor `{n, C, T}`; embeddings are `{C*n, V}` (the generic `build_inp_embd` cannot be used,
  so the graph carries a tiny token-id input struct).
- **Spread matrices, probed not derived.** Every hypercomplex linear (q/k/v/out, SAIL w1/w2/w3)
  is real-linear in its input, so the converter probes the reference `HyperLinear` module with the
  n basis vectors per channel and stores the exact `[C*n, C*n]` matrix + `[C*n]` bias. This also
  caught the lm-head component order (Python flatten is per channel `[re_*.., im_*..]`, runtime is
  interleaved, so the lm-head columns are permuted at conversion).
- **CD levels 1-7 (up to 128 real component dims) run.** The kernels are recursive, so the
  only real cap was a handful of `level <= 4` sanity asserts (now `<= 7`). The converter builds
  the spread matrix analytically (`einsum("oiq,pqr->oipr")` = exactly the module's own `w_mat`,
  verified 1.5e-6) and the CD table vectorized by multiplying all basis pairs in one batched
  recursion (level-7 table in 0.7 s). Level 7 = 128D is covered by random fixtures in the parity
  suite for **both** families: hyper 1.1e-6 / 7.6e-7, rat 6.0e-7 / 8.3e-7 (single-step /
  prefill-44), greedy exact. `tools/make_random_fixtures.py --goldens` regenerates them.
- **Probe trap:** `spread_hyperlinear` must zero the module bias before probing the n basis
  vectors - otherwise every column picks up the bias vector and the graph adds the bias again.
  Random fixtures init the bias to zero so the bug is invisible there; the first trained
  checkpoint exposed it (max_abs 13.0 -> 4.8e-6 after the fix).
- **`ggml_cd_mul`** (`ggml/include/ggml.h`, `ggml/src/ggml.c`, `ggml/src/ggml-cpu/ops.cpp`):
  elementwise Cayley-Dickson product on `{n, ...}` tensors, level 1-4 in op params. Recursive
  complex-vector kernel (n<=16); used by SAIL and by GyRoPE (rotor `cd_mul`).
- **GyRoPE:** rotor `[cos(phi), sin(phi)*u_0, ...]` in interleaved order (theta/axis from GGUF),
  built with `ggml_cos`/`ggml_sin` + repeats, applied with `cd_mul`; identity at pos 0.
- **HyperRMSNorm:** same trick as level 1 - `rms_norm` over the n*C reals with weight repeated n
  times and divided by sqrt(2), eps 5e-7.
- **Attention:** head dim `n*hs`, value channels flattened the same way; `build_attn` with
  `wo=nullptr`, then the spread out_proj + bias in the graph.
- **Parity:** `check_parity.sh` covers single-step + prefill-44 for level 1 (RAT/hyper) and levels
  2-4 (random-init fixtures, `tools/make_random_fixtures.py`); all 10 checks PASS.

## M4b status (2026-11-12) - RAT levels 2-4

- **One fused node:** `ggml_tardits_scan_cd(v, k, q, gamma, state, level)` performs, per head:
  `S_t = cd_mul(S_{t-1}, gamma) + cd_mul(v_t, conj(k_t))`, `out_t = scale * sum_k cd_mul(S_t, q_t)`
  for the whole token block. Ingest and recall are bilinear in hypercomplex components, so they
  cannot be expanded with elementwise ops without an n^2/n^3 graph explosion - hence the fused op.
- **Layouts:** v/k/q `[n, hs, H, T]`, gamma `[n, hs_v, hs_k, H]`, state `[n*hs*hs*H]` per sequence
  (per-head contiguous blocks), result 1-D = outputs then new state; `scale = 1/sqrt(n*hs)`.
- **State size** is already correct for every level via the level-1 formula
  (`ssm_d_inner * ssm_d_state = n*hs^2*H`), because n = 2*hyper_dim.
- **Parity:** goldens are the `RAT.step` recurrence (never the de Moivre scan, even for levels
  <= 3). Single-step / prefill-44: quaternion 1.6e-6 / 1.3e-6, octonion 8.3e-7 / 8.9e-7,
  sedenion 5.5e-7 / 5.2e-7; greedy chains exact; level-1 regression unchanged.
