# Upstream llama.cpp / ggml scout notes (2026-11-11 snapshot)

> Raw recon. The `RESULT_*` placeholders in section 7/8 were not filled before the scout was
> stopped; the verified build numbers live in [`../build.md`](../build.md).

Raw recon for M0. Source: actual cloned tree, not memory. Lead turns this into
`devops/upstream.md`, `devops/runtime.md`, `devops/gguf-bridge.md`, `devops/build.md`.

## Snapshot identity

| Repo | URL | HEAD | Detail |
|---|---|---|---|
| llama.cpp | `ssh://git@git-dsh/mirrors/llama.cpp.git` | `956591f4570aa6636895d90439892fef7c075b17` | `ci : remove dead snakes (#32084)`, branch `master`, version `0.9.0-dev` |
| ggml | `ssh://git@git-dsh/mirrors/ggml.git` | `cd6d2b75f5d3e4b2f3fe8e8fbc6c8b84ac80e74a` | `docs : sync ggml_type enum in gguf.md (#1685)`, version `0.29.0` |

Clone (both, shallow, ~10 s + ~3 s, no GitHub access needed):

```sh
export GIT_SSH_COMMAND='ssh -F ~/.ssh/dsh.config'   # forge ssh alias
git clone --depth 1 ssh://git@git-dsh/mirrors/llama.cpp.git llama.cpp
git clone --depth 1 ssh://git@git-dsh/mirrors/ggml.git      ggml
```

Sizes (depth-1): llama.cpp tree 238 MB (`.git` 39 MB, `models/` 75 MB of vocab GGUF
fixtures, `docs/` 42 MB images, `ggml/` 28 MB), ggml mirror 39 MB. `models/` and `*.gguf`
are gitignored except the vocab fixtures. History is absent in shallow clones; `git
fetch --unshallow` before diffing/merging against upstream.

Structural surprise vs older llama.cpp: this snapshot has a per-arch file layout
(`src/models/*.cpp`, 177 files), an in-tree **vendored ggml** (no git submodule,
no `.gitmodules`), a unified `llama` binary (`llama cli`, `llama serve`) in `app/`, a
Python `conversion/` package split out of `convert_hf_to_gguf.py`, and `docs/ops/` CSV
support matrices.

## 1. Repo anatomy - only the paths we will touch

| Concern | Path | Key anchors |
|---|---|---|
| Arch id enum | `src/llama-arch.h` | `enum llm_arch` L13, `enum llm_kv` L189, `enum llm_tensor` L522, `llm_tensor_layer` L896, `LLM_KV`/`LLM_TN` L904-975 |
| Arch/name/tensor maps | `src/llama-arch.cpp` | `LLM_ARCH_NAMES` L9, `LLM_KV_NAMES` L185, `LLM_TENSOR_NAMES` L519, `LLM_TENSOR_INFOS` L900, `llm_arch_is_recurrent` L1338, `llm_arch_is_hybrid` L1352, `llm_arch_from_string` L1324, `llama_arch_kv_name` L1508 |
| Model class base | `src/llama-model.h` | `struct llama_model` L768, `llama_model_base` L1029, `LLAMA_LOAD_LOCALS` L1092, `create_tensor` flags / `create_tensor_qkv` L1052-1070 |
| Per-arch classes + graph | `src/models/models.h` | one `struct llama_model_<arch>` each, e.g. `llama_model_llama` L133, `llama_model_base` L1029 |
| Per-arch implementation | `src/models/<arch>.cpp` | `load_arch_hparams`, `load_arch_tensors`, `build_arch_graph`, graph ctor |
| Arch -> class mapping | `src/llama-model.cpp` | `llama_model_mapping()` L43, memory selection L3278, `llama_model_rope_type()` L3663 |
| GGUF reader | `src/llama-model-loader.{h,cpp}` | `get_key()`/`get_arr_n()` h L188-207, arch parse cpp L581 |
| GGUF writer (save/round-trip) | `src/llama-model-saver.cpp` | writes every hparams field back as key, L250-400 |
| Hparams | `src/llama-hparams.{h,cpp}` | SSM fields h L207-248, `n_embd_r()`/`n_embd_s()` cpp L208/L236 |
| Graph builder API | `src/llama-graph.{h,cpp}` | `llm_graph_context` h L1036, helpers `build_inp_embd` L1265, `build_attn` L1307+, `build_rs` L1448, `build_ffn` L1181, `build_norm` L1150, `build_rope` L1274 |
| Recurrent state | `src/llama-memory-recurrent.{h,cpp}` | F32 state, per-seq rollback `n_rs_seq`, `head/size/used` |
| Tokenizer | `src/llama-vocab.{h,cpp}`, `include/llama.h` | `llama_vocab_type` enum `include/llama.h:72`, `llama_vocab_pre_type` `src/llama-vocab.h:9`, model-string dispatch `src/llama-vocab.cpp:2246`, KV keys `src/llama-arch.h:413-442` |
| ggml core | `ggml/include/ggml.h` | `GGML_MAX_DIMS 4` L222, `GGML_MAX_OP_PARAMS 64` L226, `enum ggml_op` L496, SSM/GDN APIs L2566-2700 |
| ggml impl | `ggml/src/ggml.c` (+ `ggml.cpp`) | `GGML_OP_NAME` L1007, `GGML_OP_SYMBOL` L1122, `static_assert(GGML_OP_COUNT == 102)` L1120+L1236, op constructors (e.g. `ggml_gated_delta_net` L6482) |
| CPU backend | `ggml/src/ggml-cpu/` | dispatch `ggml-cpu.c` L2108, n_tasks L2311, work-buffer sizes L3050, `ops.{h,cpp}`, `supports_op` `ggml-cpu.cpp:424` |
| Multi-device split | `ggml/src/ggml-backend-meta.cpp` | per-op split-state handlers L1090-1110 |
| ggml vendoring | `scripts/sync-ggml.sh` | copies `../ggml` files into `ggml/` and `tests/`; no submodule |
| ggml op tests | `tests/test-backend-ops.cpp` | vendored from ggml; class pattern L5191, registrations L13349 / L13949 |
| Arch smoke test | `tests/test-llama-archs.cpp` | synthesizes a GGUF per arch via `llama_arch_all()`, name-keyed random tensors, save/reload L1174, per-arch hparams cases L250-720 |
| Converter entry | `convert_hf_to_gguf.py` | argparse L46+, imports `conversion/` |
| Converter models | `conversion/` (118 files) | `base.py` (`ModelBase` L83, `TextModel` L1805, `MODEL_ARCH` registration), `__init__.py` registry |
| GGUF python lib | `gguf-py/gguf/` | `constants.py` (7217 L), `tensor_mapping.py` (3372 L), `gguf_writer.py` (1903 L), `metadata.py`, `vocab.py` |
| Docs | `docs/development/HOWTO-add-model.md` (213 L, authoritative), `docs/build.md` (CPU L33, KleidiAI L648, Android L744/834), `docs/android.md`, `docs/ops.md` + `docs/ops/*.csv`, `ggml` mirror `docs/gguf.md` (GGUF spec - not vendored into llama.cpp) |

## 2. Add a new arch - recipe (template: `llama`, minimal converter: `bloom`)

The upstream guide (`docs/development/HOWTO-add-model.md`) is accurate for this snapshot;
steps below are the concrete file list. Note: `MODEL_TENSOR`/`MODEL_ARCH` must be added on
both Python and C++ sides, and the GGUF arch string is frozen once files are published.

1. **Python arch + tensors** (`gguf-py/gguf/constants.py`)
   - add `MODEL_ARCH.TARDITS = auto()` in `class MODEL_ARCH` (L591),
   - add `MODEL_ARCH.TARDITS: "tardits"` in `MODEL_ARCH_NAMES` (L1510) - this string becomes
     `general.architecture`,
   - add any new `MODEL_TENSOR.*` in `class MODEL_TENSOR` (L781), their GGUF names in
     `TENSOR_NAMES` (L1698), and the allowed list `MODEL_TENSORS[MODEL_ARCH.TARDITS]` (L2420),
   - add HF-name -> GGUF-name patterns in `gguf-py/gguf/tensor_mapping.py` (`mappings_cfg`
     L8, `block_mappings_cfg` L~350; `{bid}` is the layer index),
   - optional custom metadata keys: add constants to `class Keys` (`constants.py:21`; use
     `"{arch}.tardits.hyper_dim"` style), else write raw keys from the converter (step 3).
2. **New converter** `conversion/tardits.py` (auto-discovered by `load_all_models()` if named
   in `conversion/__init__.py` module lists; check `_TEXT_MODEL_MODULES` there):
   ```python
   @ModelBase.register("TarditsForCausalLM")
   @ModelBase.example("ml-lab/tardits-toy")   # optional, used by CI model tests
   class TarditsModel(TextModel):
       model_arch = gguf.MODEL_ARCH.TARDITS
       def set_gguf_parameters(self): ...
       def modify_tensors(self, data_torch, name, bid): ...
       def set_vocab(self): ...
   ```
   `TextModel.__init__` (`conversion/base.py:1805`) reads `config.json`, `block_count`,
   `tensor_map = gguf.get_tensor_name_map(model_arch, block_count)`. Default
   `set_gguf_parameters` (L1903) fills the usual LLM keys; default `modify_tensors` (L1094)
   maps names via `tensor_map` and returns `[(new_name, data_torch)]`; override for complex
   split / axis folding / QKV fusion. `data_torch` is yielded as-is: GGUF row-major matches
   ggml `ne[0] = last torch dim`, so no transpose is needed.
3. **Register in C++ metadata** (`src/llama-arch.h` + `.cpp`)
   - `LLM_ARCH_TARDITS` before `LLM_ARCH_UNKNOWN`; `LLM_KV_TARDITS_*` for custom metadata;
     `LLM_TENSOR_*` for every new tensor name,
   - `LLM_ARCH_NAMES` -> `"tardits"`; `LLM_KV_NAMES` -> `"%s.tardits.<field>"`;
     `LLM_TENSOR_NAMES` -> GGUF name (`"blk.%d."` is generated by `LLM_TN`), and
     `LLM_TENSOR_INFOS` -> `{LLM_TENSOR_LAYER_INPUT|REPEATING|OUTPUT, ggml op}` for each
     (`llm_tensor_info_for()` is called by the loader, `llama-model-loader.cpp:1267`),
   - classify the arch: `llm_arch_is_recurrent()` (pure RAT/SSM) or `llm_arch_is_hybrid()`
     (attention + RAT mix). This selects the memory backend, so a pure recurrent arch that
     is missing here gets a KV cache and will not work.
4. **Model class** (`src/models/models.h` + `src/models/tardits.cpp`)
   - declare `struct llama_model_tardits : public llama_model_base` with
     `load_arch_hparams`, `load_arch_tensors`, `build_arch_graph`, nested `struct graph :
     llm_graph_context`, optional `get_rope_params`,
   - `llama_model_mapping()` case in `src/llama-model.cpp:43`,
   - `llama_model_rope_type()` case in `src/llama-model.cpp:3663` (`LLAMA_ROPE_TYPE_NONE`
     for RAT-only, normal for RealGPT/GyRoPE wrappers),
   - hybrid/recurrent memory filter lambdas in `create_memory` (`src/llama-model.cpp:3278+`)
     if the arch mixes layer types (see `QWEN3NEXT`/`KIMI_K31` branches),
   - `src/CMakeLists.txt:9` globs `models/*.cpp` without `CONFIGURE_DEPENDS`: re-run
     `cmake -B build` after adding the file.
5. **Hparams** (`src/llama-hparams.h/.cpp`): add fields for TARDITS metadata (level,
   hyper_dim, RAT decay), and extend `n_embd_s()` (recurrent state size per layer) /
   `n_embd_r()` (conv/decay state) if the arch keeps recurrent state. `LLAMA_LOAD_LOCALS`
   expands the usual locals in `load_arch_tensors`.
6. **Tokenizer**: `src/llama-vocab.cpp` - see section 6.
7. **Saver** (`src/llama-model-saver.cpp`): write every new KV key back (`add_kv(...)`) so
   save -> reload round-trips; `tests/test-llama-archs.cpp` exercises this (L1174).
8. **Tests**: add arch cases to `tests/test-llama-archs.cpp` (default fixture n_layer=2,
   n_embd=256, n_head=2, n_ff=384, n_vocab=128, tokenizer model `"test"`; extend if the arch
   needs specific hparams/layer counts). Run `build/bin/test-llama-archs -a tardits`
   (filter is a regex on `llama_arch_name`). Also `build/bin/test-quantize-fns`,
   `build/bin/test-backend-ops`.
9. **Docs**: `docs/models.md` table (optional for the private fork).

## 3. Add a new ggml op - recipe (template: `GGML_OP_GATED_DELTA_NET`)

The op surface is small and mechanical. New ops added in this snapshot (`GATED_DELTA_NET`,
`LIGHTNING_INDEXER`, `DSV4_HC_*`) show every touch point; `grep -rl DSV4_HC_COMB .` lists
them. CPU-only first is fine: other backends just report unsupported.

1. `ggml/include/ggml.h`
   - add `GGML_OP_TARDITS_RAT_SCAN` in `enum ggml_op` next to the recurrent block
     (`GGML_OP_SSM_SCAN` L577, `GGML_OP_GATED_DELTA_NET` L587; insert before `GGML_OP_UNARY`),
   - declare `GGML_API struct ggml_tensor * ggml_tardits_rat_scan(...)` near the SSM/GDN
     declarations (L2566-2700). Keep <= 6 sources (`src[0..5]`, `GGML_MAX_SRC`).
2. `ggml/src/ggml.c`
   - add `"TARDITS_RAT_SCAN"` to `GGML_OP_NAME` (L1007) **and** `GGML_OP_SYMBOL` (L1122), in
     the same slot; bump both `static_assert(GGML_OP_COUNT == 102)` (L1120, L1236),
   - implement the constructor (model: `ggml_gated_delta_net` L6482): assert dtype/contiguity/
     shapes, `ggml_set_op_params_i32(result, 0, ...)` (`GGML_MAX_OP_PARAMS` = 64 bytes, L226;
     put big config in input tensors instead), set `result->op`, `result->src[i]`.
3. CPU backend `ggml/src/ggml-cpu/`
   - declare `void ggml_compute_forward_tardits_rat_scan(...)` in `ops.h` (~L106),
   - implement in `ops.cpp` (templates: `ggml_compute_forward_gated_delta_net` L11090
     `_one_chunk`/`_f32`; `ggml_compute_forward_ssm_scan_f32` L9967): thread partition via
     `params->nth/ir0/ir1`, serial recurrence = `n_tasks = 1` style or chunked scan,
   - dispatch case in `ggml-cpu.c` compute switch (~L2108), `n_tasks` switch (~L2311),
     per-thread work-buffer size in `ggml_graph_plan` switch (~L3050),
   - `ggml_backend_cpu_device_supports_op` (`ggml-cpu.cpp:424`) if dtypes are restricted
     (e.g. F32 only).
4. Optional multi-device: case in `ggml/src/ggml-backend-meta.cpp` (~L1090) for split state;
   skip until `-sm`/multi-backend matters.
5. Tests `tests/test-backend-ops.cpp` (vendored from ggml - upstream file is
   `ggml/tests/test-backend-ops.cpp`, keep both in sync via `scripts/sync-ggml.sh`):
   add `struct test_tardits_rat_scan : public test_case` with `vars()`, `build_graph()`,
   `initialize_tensors()` (pattern L5191), then `test_cases.emplace_back(...)` in the eval
   list (L13349-style) and perf list (L13949-style). Run
   `build/bin/test-backend-ops -o TARDITS_RAT_SCAN` and check numeric parity vs a reference
   (`test-backend-ops` compares CPU vs each backend).
6. Regenerate support docs: `./build/bin/test-backend-ops support --output csv > docs/ops/CPU.csv`
   (per backend), then `./scripts/create_ops_docs.py` -> `docs/ops.md`.
7. Backends to port later: CUDA `ggml-cuda/ggml-cuda.cu`, Metal
   `ggml-metal/ggml-metal-ops.cpp` + `.metal` kernels, Vulkan/OpenCL/SYCL likewise; each
   must add the op to its switch or return false in supports_op. For M2-M4 CPU is enough.

## 4. Existing recurrent/linear-attention machinery = RAT template

This is the most important find for TARDITS RAT - the infrastructure the port needs already
exists:

| Piece | Where | What it gives us |
|---|---|---|
| `llm_build_mamba_base` | `src/models/models.h:22`, impl `src/models/mamba-base.cpp` | `build_mamba_layer` / `build_mamba2_layer`: conv state + `ggml_ssm_conv` + `ggml_ssm_scan`, recurrent cache wiring |
| `llm_build_delta_net_base` | `models.h:31`, impl `delta-net-base.cpp` | `build_delta_net()` -> `ggml_gated_delta_net`, returns `{output, new_state}`; `build_conv_state()` reads/writes conv cache via `build_rs`; `build_recurrent_attn()` runs the op + `ggml_cpy` new state into `ssm_states_all`, with `n_rs_seq` snapshot/rollback support |
| Qwen3-Next hybrid | `src/models/qwen3next.cpp` | full end-to-end example: `load_arch_tensors` for `SSM_IN/SSM_CONV1D/SSM_DT/SSM_A_NOSCAN/SSM_BETA_ALPHA/SSM_NORM/SSM_OUT`, `build_layer_attn_linear` L385 uses `build_conv_state` + `build_rs` + `build_recurrent_attn`; `is_recr(il)` splits attention vs linear layers |
| RWKV | `src/models/rwkv6-base.cpp`, `rwkv7-base.cpp` | token-shift, time-mix, WKV6/7 state layout, `build_rwkv_token_shift_load/store` |
| Recurrent memory | `src/llama-memory-recurrent.{h,cpp}` | F32 cells, `llm_graph_input_rs`, `build_rs(inp, ssm_states_all, n_embd_s(), n_seqs)`, rollback slots (`n_rs_seq`) |

`GGML_OP_GATED_DELTA_NET` is especially close to RAT semantics: it takes q,k,v,g(gate),beta,
initial state, and an op-param `K` = number of per-token state snapshots so the caller can
roll back (state `[S_v,S_v,H,n_seqs]`, output `[S_v*H, n_tokens*n_seqs + K*S_v*n_seqs]`).
For level>=4 (non-alternative split) the same trick applies: one sequential chunked kernel,
exact order, snapshots for prefill rollback.

Also useful: `build_gdn_l2_norm` (`models.h:12`, exact L2 norm with scale trick) and the
`cb()` debug hook (prints graph tensors with `llama-eval-callback`).

## 5. Converter / gguf-py anatomy

- `convert_hf_to_gguf.py` is now a thin CLI: model dir (or remote HF id), `--outfile`,
  `--outtype {f32,f16,bf16,q8_0,tq1_0,tq2_0,auto}`, `--use-temp-file`, `--no-lazy`,
  `--dry-run`, `--vocab-only`, `--split-max-size` etc. It imports `conversion` and
  `gguf-py` from the repo (run it with the repo's `gguf-py` on `sys.path`; the venv needs
  `torch` only for the converter - the file format is pure `gguf`).
- Registration: `conversion/__init__.py` has `TEXT_MODEL_MAP` (HF class name -> module) and
  module lists; `load_all_models()` imports all modules so `@ModelBase.register("HFClass")`
  decorators run. If our converter does not subclass `TextModel`, we can bypass the whole
  framework and write a standalone `convert_tardits_to_gguf.py` that uses
  `gguf.GGUFWriter` directly - recommended by `devops/state.md` (M1, no transformers).
- `GGUFWriter` (`gguf-py/gguf/gguf_writer.py`): `GGUFWriter(path, arch="tardits", ...)`,
  `add_architecture()`, `add_type()`, typed `add_uint32/add_float32/add_string/add_array`,
  and the catch-all `add_key_value(key, val, GGUFValueType.X)`. Tensor names are written by
  `add_tensor(name, tensor, raw_dtype=...)`; the writer's `add_*` metadata helpers are just
  `Keys.<Group>` strings with `{arch}` substituted (see L703-760) - that is the pattern to
  copy for `tardits.*` keys.
- Custom arch in Python = 4 edits: `MODEL_ARCH` enum, `MODEL_ARCH_NAMES`, `TENSOR_NAMES`
  (+ new `MODEL_TENSOR` values), `MODEL_TENSORS[arch]`; name patterns in `tensor_mapping.py`
  if reusing the framework. `MODEL_TENSORS` is validated when mapping (`base.py:822`), so
  every tensor the converter emits must be listed.
- Metadata contract: any key is allowed in GGUF (`general.*` reserved, `{arch}.*` for model
  params). The C++ loader reads standard keys via `llm_kv(...)` and arbitrary keys via
  `ml.get_key(std::string key, T & out, required=false)` - custom TARDITS fields need no
  GGUF spec change, only enum entries if we want them typed/arch-suffixed.
- Tensor layout: GGUF tensor dims are written as torch shape reversed; values are raw
  row-major. Complex64 has no GGUF type -> store split `real`/`imag` F32 tensors (agreed in
  `devops/state.md`); a trailing `hyper_dim` is just another axis, but ggml tensors are
  max 4D (`GGML_MAX_DIMS 4`), so flatten `[out, in, hyper_dim, 2]`-style layouts at
  conversion time (e.g. merge hyper axes into `in`).
- Quantization: std `gguf` quants are real-only. In C++, `tensor_allows_quantization()`
  (`src/llama-quant.cpp:302`) decides per tensor by dtype/name; complex/hyper/RAT tensors
  must be forced F32/F16 there (or by per-tensor overrides in `llama_model_quantize_params`).
- Reading a produced GGUF: stock `build/bin/gguf-dump`/`gguf-py` readers work for any arch
  (container only); stock llama.cpp will reject `general.architecture = tardits` at
  `llm_arch_from_string` until the C++ enum/mapping exists.

## 6. Tokenizer facts (char-level TARDITS vocab)

- Vocab type is chosen from `tokenizer.ggml.model` in `llama_vocab::impl::load`
  (`src/llama-vocab.cpp:2246`): `"llama"` (SPM), `"bert"` (WPM), `"gpt2"`/`"hybriddna"`/
  `"whitespace"` (BPE), `"t5"` (UGM), `"rwkv"`, `"plamo2"`, `"no_vocab"`/`"none"`.
- Relevant metadata keys: `LLM_KV_TOKENIZER_MODEL`, `_PRE`, `_LIST`, `_TOKEN_TYPE`,
  `_SCORES`, `_MERGES`, BOS/EOS/UNK/SEP/PAD/CLS/MASK ids, `ADD_BOS/ADD_EOS/ADD_PREFIX/
  REMOVE_EXTRA_WS`, `TOKENIZER_CHAT_TEMPLATE` (all `src/llama-arch.h:413-442`).
- Options for the char vocab, easiest first:
  1. `tokenizer.ggml.model = "gpt2"` with a ~65-256 entry token list and an empty merges
     array - BPE degenerates to single chars; detokenization returns the raw char. No C++
     change, stock tools can read the vocab.
  2. `tokenizer.ggml.model = "whitespace"` (BPE variant intended for whitespace tokens) if
     the pieces are literal chars incl. spaces.
  3. a new `llama_vocab_type` value + `impl` subclass in `llama-vocab.cpp` if we need custom
     normalization/unk policy (e.g. byte fallback for arbitrary text, a `devops/state.md`
     open question before Android). Public enum lives in `include/llama.h:72`.
- Sampling/specials need no C++ change if EOS is set via `tokenizer.ggml.eos_token_id`;
  token id -> char mapping is in the GGUF token list (client-side table). `is_eog()` is
  driven by `tokenizer.ggml.eos_token_id` / EOT/EOM keys.

## 7. Verified CPU build (this box)

Host: gcc 16.2.1, cmake 4.4.5, ninja 1.13.2, 12 cores, no GPU. `/tmp` in this agent harness
is a private tmpfs per bash call, so clone/build in a persistent dir (workspace scratch or a
terminal session) if you reproduce this.

```sh
git clone --depth 1 ssh://git@git-dsh/mirrors/llama.cpp.git llama.cpp
cd llama.cpp
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CURL=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF
cmake --build build -j8
```

- Configure: rc=0, 2 s. `ggml version: 0.29.0`, `ggml commit: 956591f` (in-tree copy reports
  the llama.cpp commit), `CMAKE_BUILD_TYPE=Release`. `-DLLAMA_CURL=OFF` is a deprecated
  no-op in this snapshot (only warning: ccache not found); no network needed - deps are in
  `vendor/`. `-DLLAMA_BUILD_BORINGSSL=ON` (used by Android CI) is the one option that
  fetches from the network.
- Build: 424 ninja steps. RESULT_BUILD_TIME. Warnings: RESULT_WARN_COUNT; errors: 0.
  Default is shared libs (`libggml*.so`, `libllama.so`); add `-DBUILD_SHARED_LIBS=OFF` for
  static (docker/Android).
- Binaries land in `build/bin/`: `llama` (unified: `llama cli`, `llama serve`), the classic
  per-tool binaries `llama-cli`, `llama-server`, `llama-quantize`, `llama-bench`,
  `llama-perplexity`, `llama-imatrix`, `llama-tokenize`, `llama-gguf-split`, ... and the
  tests `test-backend-ops`, `test-llama-archs`, `test-gguf`, etc.
- `llama --version`: RESULT_VERSION
- RESULT_BIN_EXTRA

## 8. Android build facts

- Docs: `docs/android.md` gives three paths (Android Studio project
  `examples/llama.android`, Termux CLI build, NDK cross-compile) and the cross-compile flags;
  `docs/build.md` has the KleidiAI-on-Android arm64 variant (L671-730) and the generic
  Android section (L744+).
- Local NDK: `/opt/android-sdk/ndk-bundle`, `Pkg.Revision 28.2.13676358` = **r28c**, clang
  19.0.1. Toolchain file: `/opt/android-sdk/ndk-bundle/build/cmake/android.toolchain.cmake`.
  `ANDROID_NDK` / `ANDROID_SDK_ROOT` are NOT set in the shell - pass the toolchain path or
  export `ANDROID_NDK=/opt/android-sdk/ndk-bundle`.
- Command to cross-build (verified to configure; see result below):
  ```sh
  cmake -S . -B build-android -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE=/opt/android-sdk/ndk-bundle/build/cmake/android.toolchain.cmake \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 \
    -DGGML_CPU_KLEIDIAI=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
    -DGGML_LLAMAFILE=OFF -DLLAMA_OPENSSL=OFF
  cmake --build build-android --config Release -j6
  ```
  `GGML_NATIVE=OFF` is mandatory for cross builds (docs); KleidiAI is optional acceleration
  for arm64 (runtime-dispatched kernels); `-DGGML_LLAMAFILE=OFF` (llamafile has no Android
  support); OpenMP off to avoid an NDK runtime dep. Docs also note: do not add a global
  `-march` (it raises the baseline ISA); the run on device needs `LD_LIBRARY_PATH=lib`.
  RESULT_ANDROID
- Upstream CI (`.github/workflows/build-android.yml`) uses a newer NDK
  (`29.0.14206865`), `-DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DLLAMA_BUILD_BORINGSSL=ON
  -DGGML_RPC=ON`, and Gradle for `examples/llama.android`. Our r28c works for the CMake path;
  pin whichever NDK the Lead wants in `devops/android.md`.
- The local `ndk-bundle` NDK is fine for arm64-v8a CPU; phone GPU offload later means a
  Vulkan (or OpenCL) backend build - both exist in-tree, neither verified here.

## 9. Gotchas

- **ggml is vendored, not a submodule.** `ggml/` is 1591 tracked files in this repo; no
  `.gitmodules`. `scripts/sync-ggml.sh` copies files from a sibling `../ggml` checkout
  (including `tests/test-backend-ops.cpp` and `LICENSE`). The vendored copy is **newer** than
  the ggml mirror HEAD (e.g. mirror lacks `ggml_rope_set_truncate`, has a public
  `ggml_rope_yarn_corr_dims` declaration; ~13 lines differ in `ggml.h`, ~300 in
  `ggml-cpu/ops.cpp`). Treat `llama.cpp/ggml/` as source of truth; syncing from the mirror
  would regress. Our new ops therefore edit in-tree ggml files - the fork-merge cost is
  real, keep kernel diffs localized in new files where possible (`ggml/src/ggml-cpu/ops.cpp`
  is shared infrastructure though).
- **No complex type in ggml.** `GGML_MAX_DIMS = 4`, no complex dtype; all kernels are
  real-valued. Split real/imag at conversion; hyper axes must be folded to <= 4 dims.
  The C++ port does not "know" complex - it does real-pair arithmetic (per `AGENTS.md`).
- **RAT is recurrent.** A pure RAT arch must be listed in `llm_arch_is_recurrent()` or the
  runtime allocates a KV cache; state size comes from `n_embd_s()` and the memory is F32
  (`src/llama-model.cpp:3278`), independent of weight dtype.
- **Two GGUF tensor maps must stay in sync.** Python `MODEL_TENSORS`/`TENSOR_NAMES` and C++
  `LLM_TENSOR_*`/`LLM_TENSOR_NAMES`/`LLM_TENSOR_INFOS`; the loader calls
  `llm_tensor_info_for()` for every declared tensor and throws if a tensor is missing from
  the info map (`llama-model-loader.cpp:1267`).
- **`test-llama-archs` auto-covers every arch** in `LLM_ARCH_NAMES` by synthesizing a GGUF
  from the arch's own `load_arch_hparams`/`load_arch_tensors` with name-hashed random data,
  then runs prefill/decode, mixed embd/token batches, save/reload. New arch = likely a few
  fixture cases (L250-720) plus saver keys; it is also the cheapest parity-free smoke test.
- **`src/models/*.cpp` is globbed without `CONFIGURE_DEPENDS`** -> re-run `cmake -B build`
  after adding files, otherwise the new arch silently does not compile/link.
- **LLM_KV vs LLM_TENSOR naming is frozen by published GGUFs** (upstream guide warns
  explicitly). Decide arch string(s) and tensor names before writing the M1 converter.
- **`llama_model_rope_type`** must get a case for the arch, otherwise RoPE type stays
  unknown/default (assert or silent mismatch depending on graph path).
- **Quantization**: stock k-quants are real-only; complex weights keep F32/F16 (see
  `tensor_allows_quantization`, `src/llama-quant.cpp:302`).
- **Android**: `LLAMA_BUILD_BORINGSSL=ON` (CI) fetches boringssl over the network at
  configure time; keep it OFF for offline dev. KleidiAI configure under cmake 4.4.5 emits a
  harmless CMP0169 FetchContent warning. NDK local r28c vs CI r29: not tested cross-version.
- **Mirror quirks**: ssh needs `GIT_SSH_COMMAND='ssh -F ~/.ssh/dsh.config'`; shallow depth-1
  clones have no history (`git fetch --unshallow` before merges/diffs); the forge copies are
  point-in-time, re-check HEADs before relying on them.
- **Repo/build size:** 238 MB tree, build dir BUILD_SIZE; the 75 MB `models/` vocab GGUFs
  dominate the clone - sparse-checkout or `--filter=blob:none` if clone size matters.
- **cmake/gcc**: cmake 4.4.5 + gcc 16.2.1 build clean (CMake min declared 3.14...3.28; no
  removed-policy failures). -j8 is gentle enough on 12 shared cores; full build
  BUILD_TIME_FULL_MINS min.

## 10. Open decisions for the Lead

1. **Arch granularity**: one `tardits` arch string + metadata level/hyper_dim, or separate
   `tardits_real` / `tardits_hyper` / `tardits_rat` strings? Upstream convention is one arch
   per graph shape; level is metadata. Decide before the M1 converter writes its first file
   (renames break published GGUF).
2. **Complex tensor encoding**: split `*.real` / `*.imag` tensors (state.md decision) vs a
   single tensor with a trailing 2-axis - split is kernel-friendly but doubles tensor count;
   either way, hyper axes must be folded into <= 4 dims.
3. **Tokenizer route** (section 6): stock BPE with char tokens vs custom vocab type. Affects
   public `llama_vocab_type` and the Android unknown-char policy.
4. **RAT kernel shape**: one fused `GGML_OP_TARDITS_RAT_SCAN` (like `GATED_DELTA_NET`, with
   snapshot slots) vs composing existing ops. Fused is needed for Android perf, but each
   backend then needs the op; CPU-first is fine for M2-M4.
5. **ggml patch home**: in-tree edits to `llama.cpp/ggml/` (works, but merge conflicts with
   upstream ggml sync) vs a separate ggml fork/backend loaded via `GGML_BACKEND_DL` or
   `LLAMA_USE_SYSTEM_GGML` (option exists in CMakeLists L51). Decide before writing kernels.
6. **"Runs in stock llama.cpp"**: only possible for a RealGPT `norm: pre` block if tensor
   names and metadata match an existing arch; otherwise M1's "loads and generates" means our
   fork (as `state.md` open question 1 already assumes).

## Appendix: upstream references worth reading

- `docs/development/HOWTO-add-model.md` - add-arch guide (213 lines, sections 2-3 above).
- `docs/ops.md` - per-backend op support; `GATED_DELTA_NET` supported on CPU/CUDA/MTL/
  Vulkan/SYCL/ET/HTP, `SSM_SCAN` on CPU/CUDA/MTL/Vulkan/ET/HTP - relevant for Android.
- `scripts/create_ops_docs.py` - regenerates `docs/ops.md` from `docs/ops/*.csv`.
- `docs/build.md` L33 (CPU), L648-730 (KleidiAI/Android arm64), L744 (OpenCL Android).
- `docs/android.md` - Android Studio/Termux/NDK cross-compile; `examples/llama.android`.
- `ggml` mirror `docs/gguf.md` - GGUF spec (byte layout, types, alignment, extensibility).
- `tests/test-backend-ops.cpp` and `tests/test-llama-archs.cpp` - the two test harnesses our
  new op/arch must plug into.
