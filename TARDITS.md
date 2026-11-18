# TARDITS <-> llama.cpp

This is the private fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) where the
[TARDITS](https://git.pvlb.dev/ml-lab/tardits) models learn to travel: **GGUF export first,
C++ runtime second, Android third.**

TARDITS is a research library of complex- and hypercomplex-valued language models
(Cayley-Dickson levels C, H, O, S) plus **RAT**, a linear fast-weight attention with O(1)
decode. The port targets the two models that matter: **HyperFormer** (`hyper`) and **RAT**
(`rat`). The `real` model is the "GPT from scratch" tutorial baseline and is not a port target.

## Why this exists

| Goal | Reality check |
|---|---|
| Share TARDITS hyper/RAT models as GGUF | GGUF is a container; a file is only runnable where the loader knows the arch. We start with conversion, then arch support here |
| Run TARDITS on a phone | llama.cpp already cross-compiles for Android and backs WhaleDroid's local inference provider. A patched `llama-server` + our arch is the path |
| Keep the research stack untouched | TARDITS stays PyTorch/Python; this repo only reads checkpoints/configs/vocabs from the research tree (read-only) |

## Status

**M2-M4: RAT and HyperFormer all run in llama.cpp, at every CD level (complex, quaternion,
octonion, sedenion).** `tardits` (recurrent) and `tardits-hyper` (attention) match PyTorch to
~3-13e-7 on a 44-token prefill, and stock `llama-completion` generates text from all of them.
A **real trained quaternion model** (SmolLM2 tokenizer, 49.4M params, trained to 300M tokens on
Colab) converts and speaks grammatical English through llama.cpp at 1.9e-5 parity, and the CD
path scales to **128 real dimensions** (level 7) with 10^-6 parity for both families.
Next: upstream/Android.

| Family | `arch` | Plan |
|---|---|---|
| RAT | `rat` | **first**: level 1 uses only stock ggml ops (complex = real pairs); recurrent state + complex decay; `step` parity |
| HyperFormer | `hyper` (level 1-4) | second: complex linears, GyRoPE (learned hypercomplex rotation), real-part attention, SAIL; level >= 2 needs the `cd_mul` kernel |
| RealGPT | `real` | tutorial baseline, not a target (optional smoke test only) |

Roadmap, decisions and open questions: [AGENTS.d/state.md](AGENTS.d/state.md). Project map for
agents: [AGENTS.md](AGENTS.md). Research tree (checkpoints, configs, findings):
[AGENTS.d/lina.md](AGENTS.d/lina.md).

## Trying it (once M1 lands)

```bash
# build this fork CPU-only (verified: 13m13s on t14btw; docs: AGENTS.d/build.md)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build -j 6

# converter lives in its own uv project
cd tardits2gguf
export UV_CACHE_DIR="$PWD/../.uv-cache"
uv run python -m tardits2gguf.convert \
  --ckpt ~/Projects/Deeps/LinA/.cache/rat2/rat_l1_45m_22k.pt \
  --config ~/Projects/Deeps/LinA/experiments/configs/fineweb/rat_l1_45m.yaml \
  --vocab ~/Projects/Deeps/LinA/.cache/kaggle/prep-out/fineweb/vocab.txt \
  -o ../models/tardits/rat45m.gguf

# numeric goldens for the C++ parity tests (RAT: step recurrence)
uv run python -m tardits2gguf.goldens --ckpt ... --vocab ... -o goldens/rat45m

# inspect (stock tooling reads the container; only the arch is unknown until M2)
uv run python ../gguf-py/gguf/scripts/gguf_dump.py ../models/tardits/rat45m.gguf
```

The upstream tree is untouched by our docs; the fork's additions are `AGENTS.md`,
`TARDITS.md`, `LOG.md`, `AGENTS.d/`, `tardits2gguf/`.

## Upstream

Pinned at `956591f4570aa6636895d90439892fef7c075b17` (2026-11-11), mirrored at
`mirrors/llama.cpp`. Sync policy: [AGENTS.d/upstream.md](AGENTS.d/upstream.md).
