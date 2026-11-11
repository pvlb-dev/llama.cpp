# State - decisions, status, roadmap, open questions

The map is [`../AGENTS.md`](../AGENTS.md). This file is the running state: what was decided,
what is done, what is next, and what only Master can answer. Update it whenever a milestone
moves; raw recon notes live in [`research/`](research/).

## Decisions

| Date | Decision | Consequence |
|---|---|---|
| 2026-11-11 | **This repo is our private fork of upstream llama.cpp.** Placeholder commit `7e72663` replaced by upstream `956591f` (2026-11-11); `upstream` remote points at `mirrors/llama.cpp` | TARDITS archs/kernels live here; upstream stays mergeable; see [`upstream.md`](upstream.md) |
| 2026-11-11 | **First milestone is GGUF export**, not C++ kernels | Converter in Python first; the C++ runtime is phase 2 |
| 2026-11-11 | `ggml` and `llama.cpp` come from the `mirrors` org on the forge, not GitHub | Clones need no GitHub access; pin commits, see [`upstream.md`](upstream.md) |
| 2026-11-11 | Scope = the three TARDITS families (`real`, `hyper`, `rat`), char-level tokenizer | See [`tardits.md`](tardits.md) and [`gguf-bridge.md`](gguf-bridge.md) |

## Status

Work state lives in the issues: [#1](https://git.pvlb.dev/ml-lab/llama.cpp/issues/1) (bootstrap, closed), [#2](https://git.pvlb.dev/ml-lab/llama.cpp/issues/2) (M1 converter, open), [#3](https://git.pvlb.dev/ml-lab/llama.cpp/issues/3) (M2 arch, open).

| Area | State |
|---|---|
| Fork / git | done: master = `956591f` + docs commit, signed as `dsh`, remotes configured ([`git.md`](git.md)) |
| Project map + devops | this commit: `AGENTS.md`, 10 topic files, `input/` box |
| Toolchain / stock build | **verified**: full CPU-only build 13m13s, `llama-cli 0.9.0-dev` (commit 956591f45), 72 ctest tests, `test-llama-archs` 151/151 - see [`build.md`](build.md) |
| GGUF converter | **not started** - next milestone |
| `tardits` arch in C++ | not started (phase 2) |
| Android | not started (phase 3); integration target is WhaleDroid's local-inference provider |

## Roadmap

Milestones, not promises. Each ends with a reviewable artifact and a documented acceptance
check.

**M0 - bootstrap (this commit).** Fork, map, devops files, toolchain verified (see
[`build.md`](build.md)). Upstream recipes distilled into [`runtime.md`](runtime.md) and
[`gguf-bridge.md`](gguf-bridge.md); TARDITS evidence in
[`research/tardits-inventory.md`](research/tardits-inventory.md).

**M1 - GGUF export.** A standalone `convert_tardits_to_gguf.py` (uses `gguf-py`, **no**
`transformers` dependency) that turns a TARDITS checkpoint + its YAML into a GGUF file:
- arch string + metadata (level, hyper_dim, n_head, n_embd, n_layer, block_size, norm,
  vocab, tokenizer), tensor names per [`gguf-bridge.md`](gguf-bridge.md)
- complex values stored as **split real/imag f32 tensors** (rationale in that file)
- acceptance: `gguf-dump` is clean; stock llama.cpp tooling can read the metadata; a
  RealGPT checkpoint produces the same logits as PyTorch for a fixed token sequence
  (max-abs diff documented); the GGUF loads and generates in the fork
- open sub-question: whether M1's "runs" means stock llama.cpp (needs an exact arch match)
  or our fork with a minimal `tardits` arch - see open question 1

**M2 - RealGPT runtime in the fork.** Register `tardits` arch, build the real-valued
graph (norms, qkv, RoPE, causal attention, SwiGLU, output), greedy decode parity vs `tgen`.
This is also the C++ training ground ([`cxx.md`](cxx.md)).

**M3 - hypercomplex.** Complex-pair ops (mul, conjugate), `HyperLinear` via a conversion-time
real spread matrix (no custom matmul kernel needed), amplitude RMSNorm, GyRoPE, Hermitian
attention, SAIL; parity per op and end-to-end for levels 1-4. Level >= 4 keeps the exact
sequential recurrence (non-associative algebra).

**M4 - RAT.** Linear fast-weight attention: chunked prefill scan + O(1) step, fixed-size
state tensors, `forward == step` parity. Existing llama.cpp linear-attention/SSM archs are
the template ([`runtime.md`](runtime.md)).

**M5 - Android.** Cross-build the fork with the NDK (arm64), run it as the local
`llama-server` behind WhaleDroid's provider entry; quant story (Q4_0/binary size/thermals)
investigated after M2-M4, see [`android.md`](android.md).

**M6 - sharing.** Decide what "share ggufs" means: release files without a runtime are only
metadata-compatible; a usable release needs either our patched binaries or an upstreamed arch.
Not before M2.

## Open questions (Master)

1. **First export target:** RealGPT's default `norm: branch` is a post-norm variant that no
   stock llama.cpp arch matches; `norm: pre` is closer to a Llama-style pre-norm block but
   still has an attention-output bias and an LM-head bias. Recommendation: export `norm: pre`
   for M1 and accept a minimal `tardits` arch in our fork (so "unmodified llama.cpp" is not a
   hard M1 requirement); the branch variant follows for free once the arch exists.
2. **Tokenizer target:** char-level vocab from Shakespeare (~65 tokens) means arbitrary text
   contains unknown characters. For app use, switch to a byte-level vocab later, or accept
   `unk` handling for the demo. Decide before M5, not before M1.
3. **Quantization:** complex/hypercomplex weights do not map to the stock int quants. Policy
   for M5: f16 weights first, then evaluate a complex-aware quant. Do not promise Q4_0 for
   `hyper`/`rat` until measured.
4. **Demo checkpoint:** which one is the showcase - Shakespeare toy, or the FineWeb 11-48M
   runs? Affects the M6 release.
5. **Upstreaming:** do we ever want the `tardits` arch merged upstream (real value: others can
   run our GGUF with stock llama.cpp), or is the private fork + released binaries enough?

## Facts worth keeping

- Upstream pinned commit: `956591f4570aa6636895d90439892fef7c075b17` (2026-11-11, mirrors/llama.cpp).
- TARDITS source of truth: `ml-lab/tardits` - `docs/model-internals.md` and `AGENTS.md`; the
  local read-only checkout on this box is `~/Projects/tardits` (never modify it from here).
- The previous placeholder commit `7e72663` (Master's initial README/LICENSE) is still
  reachable in `origin`'s reflog for rollback.
- This repo is private, but GGUF/checkpoint files are still kept out of git (`*.gguf`, `*.pt`,
  `models/`); converted files go to `models/tardits/` (gitignored).
