# State - decisions, status, roadmap, open questions

The map is [`../AGENTS.md`](../AGENTS.md). Raw recon: [`research/`](research/).
Research tree (read-only): [`lina.md`](lina.md).

## Decisions

| Date | Decision | Consequence |
|---|---|---|
| 2026-11-11 | **This repo is our private fork of upstream llama.cpp.** Placeholder commit `7e72663` replaced by upstream `956591f`; `upstream` remote = `mirrors/llama.cpp` | TARDITS archs/kernels live here; upstream stays mergeable ([`upstream.md`](upstream.md)) |
| 2026-11-11 | **Port target is `hyper` + `rat`; `real` is not a target** (Master, 2026-11-11) | real only as an optional 30-line smoke test; the plan does not depend on it |
| 2026-11-11 | **GGUF export is the first milestone**, Python converter before C++ | [`gguf-bridge.md`](gguf-bridge.md) |
| 2026-11-11 | **Python lives in a separate uv project `tardits2gguf/`** | upstream root `pyproject.toml` pins `requires-python >=3.10,<3.15`; tardits needs >=3.13. Extending the root project would edit upstream files and still fail resolution |
| 2026-11-11 | Sources come from the forge `mirrors` org; `ggml` is vendored in-tree | no GitHub dependency, no submodules |

## Status

| Area | State |
|---|---|
| Fork / git | done: `master` = upstream `956591f` + our commits, signed, pushed |
| Project map + devops | done; 11 topic files + recon |
| Python env | **done**: `tardits2gguf/.venv` - `tardits 0.3.0` (PyPI), `torch 2.15.0+cu132` (runs CPU-only), `gguf 0.19.0` editable from `./gguf-py` |
| Checkpoint validation | **done**: PyPI tardits strict-loads the LinA checkpoints - RAT 44.76M floats (22.27M complex elements, 12L/512x64/b1024, ASCII-96) and hyper 11.26M floats (9L/296x8) |
| Parity probe | **done**: scan vs recurrence max abs diff **7.83e-3** at T=16 (44M RAT); goldens must use `step` (LinA #23) |
| Stock build | done earlier: CPU-only 13m13s, `llama-cli 0.9.0-dev` (commit `956591f45`) |
| GGUF converter | **working** - `tardits2gguf/`; RAT 44M (388 tensors, 177.7 MB) and hyper 11M (292, 44.8 MB) convert with exact round-trip; stock `llama-gguf` reads them, stock `llama-cli` rejects `unknown model architecture: 'tardits'` (expected until M2) |
| Goldens | **done** - `tardits2gguf/goldens/rat45m.*` and `hyper11m.*` (RAT: `step` path; scan-vs-step abs drift 5.07e-3 at T=44) |
| `tardits` arch (RAT) | **M2 done**: recurrent state via `llama_memory_recurrent`, fused `ggml_tardits_scan`; prefill parity **3.3e-6**, greedy exact, generates text |
| `tardits-hyper` arch (HyperFormer) | **M3 done** (level 1): attention + KV cache, GyRoPE, folded real out_proj, SAIL; parity 1.9e-6 |
| `tardits-hyper` levels 2-4 | **M4a done**: `ggml_cd_mul` op, probe-derived spread matrices, interleaved component layout; quaternion **5.1e-7**, octonion **5.4e-7**, sedenion **3.3e-7** (single-step) and ~4-7e-7 prefill-44, greedy exact, all generate |
| `tardits` (RAT) levels 2-4 | **M4b done**: fused `ggml_tardits_scan_cd` (bilinear ingest + decay + recall, one node); quaternion **1.6e-6**, octonion **8.3e-7**, sedenion **5.5e-7**, prefill-44 ~5-13e-7, greedy exact, all generate |
| Parity harness | `tardits2gguf/tools/{tardits_parity,tardits_prefill}.cpp` + `check_parity.sh` (**16 checks**: single-step + prefill-44 for RAT and HyperFormer at levels 1-4); random fixtures via `make_random_fixtures.py`; goldens in `tardits2gguf/goldens/` |
| CD levels | **levels 1-7 run** (up to 128 real dims) for both families; level-7 random fixtures in the 20-check parity suite (hyper 1.1e-6, rat 6.0e-7) |
| WereRAT checkpoint | `models/wereat/tessa-step31500-infer.pt` (292 MB, step 31500, huggingface teacher SmolLM2-135M cached in `.hf-cache/`); GGUF `models/wereat/tessa-step31500.gguf` (402 MB f32) |
| Tokenizers | **M4c done**: char-level RWKV default; BPE via `--tokenizer-dir` (SmolLM2 -> `tokenizer.ggml.pre = smollm`, vocab 49152); exact vs HF on 95/95 encode + 95/95 detok (`tools/check_tokenizer.py`); char GGUFs byte-identical |
| WereRAT / Tesseract | **working**: `tesseract` arch loads the hijack step-31500 checkpoint (level-1 RAT trunk + SmolLM2 E/tied head + real bridge); parity **4/4** at 1.9e-5..2.6e-5 (step recurrence), tokenizer + generation OK, CPU 458 MB RSS / ~31 tok/s. See [`wereat.md`](wereat.md) |
| Trained checkpoint | **done**: `hyper-l2-smollm2-e1` (level 2, 49.36M params, SmolLM2 BPE, FineWeb) finished at **step 48828 / 300.0M tokens / loss 4.55** (16h48m on a T4). Final checkpoint sha256 `4b6168d9...`, GGUF `models/tardits/hyper_l2_smollm2_final.gguf`; Python vs llama.cpp prefill **1.907e-05** (PASS); speaks grammatical English (samples in [`colab.md`](colab.md)). |
| Android | not started (M5) |

Work state: [#1](https://git.pvlb.dev/ml-lab/llama.cpp/issues/1) (bootstrap, closed),
[#2](https://git.pvlb.dev/ml-lab/llama.cpp/issues/2) (M1 converter, closed),
[#3](https://git.pvlb.dev/ml-lab/llama.cpp/issues/3) (M2 RAT runtime, closed),
[#4](https://git.pvlb.dev/ml-lab/llama.cpp/issues/4) (M3 hyper runtime, closed),
[#5](https://git.pvlb.dev/ml-lab/llama.cpp/issues/5) (M3 risks note, closed),
[#6](https://git.pvlb.dev/ml-lab/llama.cpp/issues/6) (M4 levels 2-4, open).

## Roadmap

**M1 - done (`9edc028`).** `tardits2gguf/` converter: checkpoint + YAML + vocab -> GGUF with
arch `tardits` metadata and split real/imag f32 tensors. Remaining follow-ups: tokenizer smoke
test in llama.cpp once the arch loads (M2), and levels 2-4 conversion once `cd_mul` exists (M4).
- first real artifacts: RAT level 1 (`rat_l1_45m_22k.pt` / `rat_l1_33m` / `rat_l1_22m` with the
  FineWeb ASCII-96 vocab), then HyperFormer level 1 (`hyper_11m`)
- acceptance: re-read GGUF equals the split state_dict; `gguf-dump` clean; tokenizer round trip;
  golden logits from the `step` path recorded next to the file
- `real` only if a 1-hour smoke test of the plumbing is wanted

**M2 - RAT level 1 runtime (C++). DONE.** Arch registered, recurrent state via
`llama_memory_recurrent` (`n_embd_s = 2*H*hs*hs` derived from the SSM fields), and the
recurrence is one fused op `ggml_tardits_scan` (CPU f32) instead of a graph unroll - the
unroll blew the graph node budget (`graph_max_nodes = 8*n_tensors`). Verified: 44-token prefill
parity **3.3e-6** (single ubatch and `n_ubatch=16` split), greedy-8 identical to PyTorch
`[0, 52, 72, 69, 0, 83, 84, 65]`, and stock `llama-completion` generates
`"... is the same thi"` from `"The quick brown fox"`. Limits: `n_seqs == 1`, no
`test-backend-ops` case for the op, no save support (by design). Next: M3 HyperFormer.

**M3 - HyperFormer level 1 runtime. DONE.** One arch string per memory layout:
`tardits` = recurrent families (RAT), `tardits-hyper` = attention families (HyperFormer) - a
hybrid arch made the unused half of the memory input crash, and the shipped families are
uniform. GyRoPE runs on stock `ggml_cos`/`ggml_sin` + repeats; attention reuses `build_attn`
with `2*hs` real channels per head and a KV cache; the complex `out_proj` is folded into one
real matrix at conversion and applied by `build_attn`. Verified in
`tardits2gguf/tools/check_parity.sh`: 4/4 PASS (`rat` 3.3e-6 / 3.8e-6, `hyper` 1.9e-6 / 1.9e-6),
greedy chains exact, both families generate via stock `llama-completion`.

**M4 - levels 2-4. DONE (both families, `44411d817`).** `ggml_cd_mul` (CPU f32, levels 1-4)
plus probe-derived real spread matrices for every hypercomplex linear; interleaved component
layout per channel; GyRoPE generalised to n components; HyperRMSNorm uses the same
rms_norm/sqrt(2) trick; the RAT recurrence/ingest/recall are bilinear, so one fused
`ggml_tardits_scan_cd` node does decay + ingest + recall for a whole token block (level in op
params, gamma `[n,hs_v,hs_k,H]`, state `[n*hs*hs*H]`). Level-1 `ggml_tardits_scan` untouched.
Parity: hyper levels 2-4 3.3e-7..5.4e-7, RAT levels 2-4 5.5e-7..1.6e-6, greedy exact,
`check_parity.sh` 16/16. Remaining follow-up: true CTest fixture (tiny GGUF in the build tree).

**M4d - a real trained checkpoint (in flight, not blocking).** `hyper-l2-smollm2-e1` on Colab:
HyperFormer level 2, 49.36M params, FineWeb + SmolLM2 BPE (49152 vocab), ~7k tok/s on a T4,
Drive checkpoints every 15 min; pipeline and collect/verify commands in [`colab.md`](colab.md).

**M5 - Android.** Cross-build the fork (NDK r28c, arm64), run as the local `llama-server`
behind WhaleDroid's provider; quant policy measured, not assumed ([`android.md`](android.md)).

**M6 - sharing.** Release GGUFs + patched binaries or upstream the arch (open question 5).

## Open questions (Master)

1. ~~Runtime order~~ resolved: both level-1 families run (M2/M3); M4 starts with the `cd_mul`
   op on standalone fixtures, then RAT level 2, then hyper levels 3-4 (#6).
2. **Tokenizer:** char-level ASCII-96 is fine for the demo. The real deployment direction is
   Master's `hijack` pipeline (`~/Projects/Deeps/hijack`): borrow the teacher's tokenizer +
   embedding + LM head and replace only the transformer core with RAT; if that validates, it
   becomes the goto pipeline for the **tesseract** series ("Tessa"). Consequence for the port:
   keep vocab/tokenizer fully metadata-driven (any vocab size, teacher BPE), do not bake in
   char-level assumptions; the GGUF loader already takes `n_vocab` from the file.
3. **Quantization:** complex/hypercomplex weights do not map to stock int quants. For M5:
   f16 first, then measure a complex-aware quant. Do not promise Q4_0 for `hyper`/`rat`.
4. **Showcase checkpoint:** 44M FineWeb RAT (best result, 22.27M complex elements) or the
   22M/33M for speed? Default: export all three, demo the 44M.
5. **Distribution:** always a patched fork + released binaries, or also try to upstream the
   `tardits` arch? Upstream is hostile to niche archs; our private binaries are the honest
   default.

## Facts worth keeping

- Upstream pinned: `956591f4570aa6636895d90439892fef7c075b17` (mirrors/llama.cpp).
- Python project: `tardits2gguf/` (`uv run ...`; `UV_CACHE_DIR=$PWD/.uv-cache` is ignored by
  the sandbox - always set it, plus `UV_PYTHON_INSTALL_DIR`).
- Torch note: the venv has PyPI `torch 2.15.0+cu132` (runs CPU-only fine); the `pytorch` CPU
  index pin did not take effect for this resolution. Revisit only if disk/download matters.
- Vocab order is the **file order**, never `sorted(set)` (FineWeb `\n`=95, Shakespeare `\n`=0);
  see [`research/lina-notes.md`](research/lina-notes.md) §3.
- `tardits2gguf/` is a standalone uv project on purpose (upstream root `requires-python`
  `>=3.10,<3.15` vs tardits `>=3.13`); always set `UV_CACHE_DIR=$PWD/.uv-cache` (sandbox).
- TARDITS param counts: PyTorch `numel()` counts complex elements as one, so 22.27M
  "params" = 44.76M real floats. GGUF F32 bytes = 2 x complex count x 4.
- Goldens for the 44M RAT: prompt "The quick brown fox jumps over the lazy dog." (44 ids,
  FineWeb ASCII-96), `goldens/rat45m.npz`; greedy 8 = `[14, 0, 65, 78, 68, 0, 84, 72]`.
  Hyper 11M greedy 8 = `[0, 52, 72, 69, 0, 83, 84, 79]`. RAT goldens are the `step` recurrence;
  the scan (`forward`) is ~5e-3 absolute away and is not a reference.
- Research tree: `~/Projects/Deeps/LinA` (read-only); RAT2 is on hold (operator decision
  2026-10-30) - port shipped RAT v1, not RAT2.
