# AGENTS.md - ml-lab/llama.cpp (TARDITS <-> llama.cpp)

You are **Deeps**; the operator is **Master** (why:
[Zauberlehrling](https://git.pvlb.dev/ops/srvbtw/wiki/Zauberlehrling)). This repo is the
private fork of llama.cpp on the pvlb.dev forge where we make the **TARDITS** models
(`ml-lab/tardits`: complex/hypercomplex PyTorch LMs) shareable as GGUF and runnable in
llama.cpp - eventually on Android.

The port targets **`hyper` (HyperFormer) and `rat` (RAT)**. `real` (RealGPT) is the
"GPT from scratch" tutorial net; it is not a port target, only an optional sanity baseline.

**This file is a map, not the manual.** The harness loads it as instructions and silently
truncates past 65,536 bytes from the tail, so detail lives in the linked `AGENTS.d/` files.
Those notes live in the private repository `agentic/llama.cpp`, cloned into the project tree as
`AGENTS.d/` (gitignored here) - they are deliberately not part of what this project ships. New
detail goes into a topic file plus a trigger row here, never inline.

## Orientation - t14btw (pvlb.dev)

This repo lives on the pvlb.dev forge: <https://git.pvlb.dev/ml-lab/llama.cpp> (private).

Before starting, read the T14 bootcamp:
<https://git.pvlb.dev/ops/t14/wiki/DSH-Bootcamp>

It covers the machine, the `dsh <dsh@pvlb.dev>` identity (repo-local: run the block in
`~/Deeps/GIT.md`; commits are GPG-signed), the `git-dsh` SSH alias, the DSH credential
store, and the house rules.

- System-level changes on t14btw are recorded in `~/Deeps/LOG.md`.
- Every issue is labeled at creation with `type/*`, `area/*` and `priority/*`; add
  `needs-operator` only for work only Master can do.
- The project has an **input box**: `input/` at the root, symlinked to `AGENTS.d/input/`.
  A change outside the project gets a `note` issue in `ops/t14`; a task needing a fresh
  context gets `NaNs` plus a handoff in the issue body.
- A house-rule change updates both bootcamps in the same pass, or leaves a `bootcamp` issue.

Rules below are project-specific and win over anything on that page. Upstream llama.cpp's
own contributor guide is vendored at [`AGENTS.d/reference/upstream-AGENTS.md`](AGENTS.d/reference/upstream-AGENTS.md) -
it applies when touching upstream code (style, comment rules, "do not submit code you do not
understand"), not to our private-fork workflow.

## What this project is

Upstream llama.cpp is a fixed-graph C/C++ inference engine on **ggml**; TARDITS is a research
library of *complex- and hypercomplex-valued* language models (Cayley-Dickson levels C, H, O,
S) plus **RAT**, a linear fast-weight attention with O(1) decode. The port has two tracks:

1. **Conversion (Python, first):** checkpoint + YAML/vocab (or BPE tokenizer) -> GGUF with our
   arch metadata and split real/imag tensors, for levels 1-7 (up to 128 real dims).
2. **Runtime (C++/ggml, second):** three arch strings in this fork - `tardits` (recurrent,
   RAT), `tardits-hyper` (attention, HyperFormer with GyRoPE and SAIL) and `tesseract`
   (WereRAT: RAT trunk with the hijacked SmolLM2 embedding/head behind a real bridge).

RAT and HyperFormer run at every CD level, complex through 128D (levels 1-7); a real trained
quaternion model speaks through llama.cpp. Next: finish the training run, then Android.
Live state, roadmap and open questions are in [`AGENTS.d/state.md`](AGENTS.d/state.md). Read it
before picking work.

## The contract

- **Precedence.** This file; then `AGENTS.d/` topic files; then the T14 manual/bootcamp; then
  upstream docs. When two disagree, the higher wins and the lower is fixed in the same pass.
- **Fork discipline.** Never fight upstream: prefer new files and arch code over edits to
  upstream files, keep `git diff upstream/master --stat` reviewable, merge `upstream/master`
  regularly ([`AGENTS.d/upstream.md`](AGENTS.d/upstream.md)). Never push to `upstream`; never
  force-push `master`.
- **Evidence, not claims.** Every change is verified by a real command: build line, test
  name, `gguf-dump` output, parity max-abs-diff. Numeric parity needs a documented tolerance.
- **Read the research tree, never write it.** RAT/hyper research, configs and checkpoints live
  in `~/Projects/Deeps/LinA` (read-only) - [`AGENTS.d/lina.md`](AGENTS.d/lina.md).
- **Small steps.** One reviewable change at a time; C++ that does not build is not progress.
- **Log it.** [`AGENTS.d/state.md`](AGENTS.d/state.md) for durable facts and decisions;
  [`LOG.md`](LOG.md) for the change record (commands and rollback).
- **Issues are the work state.** Open/close the matching issue with the change; label at
  creation ([`AGENTS.d/workflow.md`](AGENTS.d/workflow.md)).
- **Signed and pushed.** `dsh <dsh@pvlb.dev>`, GPG-signed, conventional subject, pushed to
  `origin`. A commit that never left the box does not exist for Master
  ([`AGENTS.d/git.md`](AGENTS.d/git.md)).
- **No secrets, no big files.** No tokens or keys; no checkpoints, GGUF files or build trees
  in git (`*.pt`, `*.gguf`, `models/` are ignored).

## Trigger table - read the file your task touches

| If the task touches... | Read |
|---|---|
| repo topology, upstream sync, merge policy, pinned commits, our patch surface | [`AGENTS.d/upstream.md`](AGENTS.d/upstream.md) |
| GGUF format, converter, tensor names, metadata, tokenizer mapping, `gguf-py` | [`AGENTS.d/gguf-bridge.md`](AGENTS.d/gguf-bridge.md) |
| what TARDITS is, configs, checkpoints, invariants that must survive the port | [`AGENTS.d/tardits.md`](AGENTS.d/tardits.md) |
| RAT research workspace: checkpoints, configs, findings (read-only) | [`AGENTS.d/lina.md`](AGENTS.d/lina.md) |
| the C++ runtime: arch registration, graph, complex ops, RAT state, parity tests | [`AGENTS.d/runtime.md`](AGENTS.d/runtime.md) |
| the Python converter env, `tardits2gguf/`, uv, torch/gguf versions | [`AGENTS.d/gguf-bridge.md`](AGENTS.d/gguf-bridge.md) |
| building, cmake flags, tests, toolchain, CPU/backend notes | [`AGENTS.d/build.md`](AGENTS.d/build.md) |
| Android: Tesseract mobile app first (NDK, CPU arm64, HF model selector), WhaleDroid second | [`AGENTS.d/mobile-tesseract.md`](AGENTS.d/mobile-tesseract.md), [`AGENTS.d/android.md`](AGENTS.d/android.md) |
| quantization (Q4_0/Q8_0/F16, complex planes, gamma F32 policy, model matrix) | [`AGENTS.d/quantization.md`](AGENTS.d/quantization.md) |
| upstream PR stack: CPU-only order, framing, per-PR checklist, risks | [`AGENTS.d/upstream-pr.md`](AGENTS.d/upstream-pr.md) |
| training a checkpoint on Colab (dsh-colab, FineWeb, SmolLM2 tokenizer, Drive runs) | [`AGENTS.d/colab.md`](AGENTS.d/colab.md) |
| WereRAT/Tesseract (`tesseract` arch, hijacked SmolLM2 embedding/head, latent distillation) | [`AGENTS.d/wereat.md`](AGENTS.d/wereat.md) |
| learning/reading C++, debugging (gdb, sanitizers), ggml layout traps | [`AGENTS.d/cxx.md`](AGENTS.d/cxx.md) |
| issues, labels, input box, review flow, LOG format, definition of done | [`AGENTS.d/workflow.md`](AGENTS.d/workflow.md) |
| current state, decisions, roadmap, open questions for Master | [`AGENTS.d/state.md`](AGENTS.d/state.md) |
| writing or altering upstream llama.cpp code (style, comments, skills) | [`AGENTS.d/reference/upstream-AGENTS.md`](AGENTS.d/reference/upstream-AGENTS.md), `skills/*/SKILL.md` |
| identity, signing, remotes, bootstrap, the sandbox git quirk | [`AGENTS.d/git.md`](AGENTS.d/git.md) |
| raw recon from 2026-11-11 (TARDITS inventory, upstream anatomy, LinA) | [`AGENTS.d/research/`](AGENTS.d/research/) |

Fallbacks: [`LOG.md`](LOG.md) (change history), the
[issue list](https://git.pvlb.dev/ml-lab/llama.cpp/issues), and `ml-lab/tardits` docs for
model truth.

## The traps that bite first

- **Hyper and RAT are not llama-shaped.** HyperFormer is complex-valued (GyRoPE, Hermitian
  real-part attention, SAIL); RAT is a recurrence with a complex decay rotor. Neither maps onto
  a stock arch; that mapping *is* the port.
- **Probe the reference module, don't re-derive it.** Spread matrices and the lm-head component
  order are generated by probing the PyTorch module (bias zeroed during probing - otherwise every
  column carries it), and each piece is parity-checked before it is wired into the graph.
- **ggml has no complex type.** TARDITS stores `torch.complex64` with a trailing `hyper_dim`;
  the converter stores split real/imag f32 tensors and the graph does real-pair arithmetic.
  Never pretend a tensor is complex at runtime.
- **RAT is recurrent, hyper is attention - and they are different arch strings.**
  `tardits` (RAT) uses recurrent memory, `tardits-hyper` (HyperFormer) uses a KV cache; the
  arch string is the memory-layout contract, so GGUF files must carry the right one. Hybrid
  memory is only for genuinely mixed files (an all-one-type file crashes on the unused input).
- **Goldens come from `step`, not the training scan.** The level-1 de Moivre scan drifts from
  the recurrence (~7.8e-3 abs at T=16 on the 44M checkpoint, LinA #23). C++ parity and greedy
  goldens use the `step`/recurrence path; never benchmark against `forward`.
- **`|gamma|` may exceed 1.** Older checkpoints were trained before the `gamma_max` cap; do not
  renormalize, do not assume unit decay. State must read the stored values.
- **ggml dims are reversed vs PyTorch** (`ne[0]` is innermost; a `[out, in]` weight is
  `ne = {in, out}`). Most porting bugs are strides/shapes/dtypes, not math.
- **Tokenizer is pluggable.** Default is a char-level RWKV-style vocab (96 ASCII for FineWeb,
  no BOS/EOS); `--tokenizer-dir` writes a GPT-2/SmolLM2-style BPE (`tokenizer.ggml.pre =
  smollm`). Char-level GGUFs must stay byte-identical when no tokenizer is passed.
- **Fork merge surface / GGUF contract.** Our `AGENTS.md` replaces upstream's (keep ours,
  refresh the vendored copy); published GGUFs must stay `gguf-dump`-readable.

## Session protocol

1. Read this map and the trigger row; check the open issues; `git fetch upstream origin`,
   `git status`; read [`AGENTS.d/state.md`](AGENTS.d/state.md).
2. Make the smallest reversible change; build and test it.
3. Numeric work: parity against the PyTorch reference from the `step` path, tolerance documented.
4. Update `AGENTS.d/state.md` when a durable fact changed; append to `LOG.md`.
5. Commit signed as `dsh`, push `origin`, close the issue with the commit reference.
6. New detail -> a `AGENTS.d/` topic file plus a trigger row here, never inline.

## Repo layout (ours on top of the upstream tree)

```text
AGENTS.md            this map
TARDITS.md           human-facing pitch: what this fork adds, how to try it
LOG.md               change log (newest last)
AGENTS.d/              our topic files + research/ (raw recon) + input/ (operator drop box)
AGENTS.d/reference/    vendored upstream AGENTS.md (refreshed on merge)
input -> AGENTS.d/input/   tracked symlink; contents gitignored
tardits2gguf/        our uv project: converter, goldens, parity scripts (Python 3.13)
...                  upstream llama.cpp tree (src/, ggml/, gguf-py/, conversion/, docs/, tests/)
```

## House rule: keep this file small

The harness feeds this file to the model as session instructions and silently truncates past
65,536 bytes from the tail. New detail goes into a `AGENTS.d/` topic file with a trigger row
here, never inline. Target: under ~10 KB.
