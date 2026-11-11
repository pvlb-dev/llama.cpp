# TARDITS <-> llama.cpp

This is the private fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) where the
[TARDITS](https://git.pvlb.dev/ml-lab/tardits) models learn to travel: **GGUF export first,
C++ runtime second, Android third.**

TARDITS is a research library of complex- and hypercomplex-valued language models
(Cayley-Dickson levels C, H, O, S) plus **RAT**, a linear fast-weight attention with O(1)
decode. llama.cpp is the C/C++ inference engine on ggml that the rest of the world uses to
run GGUF files - including our phone.

## Why this exists

| Goal | Reality check |
|---|---|
| Share TARDITS models as GGUF | GGUF is a container; a file is only runnable where the loader knows the arch. We start with conversion, then arch support here |
| Run TARDITS on a phone | llama.cpp already cross-compiles for Android and backs WhaleDroid's local inference provider. A patched `llama-server` + our arch is the path |
| Keep the research stack untouched | TARDITS stays PyTorch/Python; this repo only reads its checkpoints and YAML |

## Status

Nothing runnable yet. **M1: GGUF export** is the current milestone.

| Family | `arch` | Plan |
|---|---|---|
| RealGPT | `real` | first: real-valued graph, then full parity with `tgen` |
| HyperFormer | `hyper` (level 1-4) | complex pairs as real tensors; `HyperLinear` folded to a real matmul at conversion; level >= 4 exact sequential recurrence |
| RAT | `rat` | recurrent state + chunked prefill scan; `forward == step` parity |

Roadmap, decisions and the open questions for Master: [devops/state.md](devops/state.md).
Project map for agents: [AGENTS.md](AGENTS.md).

## Trying it (once M1 lands)

```bash
# build this fork CPU-only (verified: 13m13s on t14btw; docs: devops/build.md)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build -j 6

# convert a TARDITS checkpoint (planned script, M1)
python convert_tardits_to_gguf.py --ckpt examples/saved/real.pt --config examples/configs/real.yaml \
    --vocab examples/saved/shakespeare/vocab.txt -o models/tardits/real.gguf

# inspect, then run
PYTHONPATH=gguf-py ./gguf-py/gguf/scripts/gguf_dump.py models/tardits/real.gguf
./build/bin/llama-cli -m models/tardits/real.gguf -p "ROMEO:" -n 32
```

The upstream tree is untouched by our docs; the fork's additions are `AGENTS.md`,
`TARDITS.md`, `LOG.md`, `devops/`, and the converter script.

## Upstream

Pinned at `956591f4570aa6636895d90439892fef7c075b17` (2026-11-11), mirrored at
`mirrors/llama.cpp`. Sync policy: [devops/upstream.md](devops/upstream.md).
