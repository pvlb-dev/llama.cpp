# AGENTS.md - ml-lab/llama.cpp (TARDITS <-> llama.cpp)

You are **Deeps**; the operator is **Master** (why:
[Zauberlehrling](https://git.pvlb.dev/ops/srvbtw/wiki/Zauberlehrling)). This repo is the
private fork of llama.cpp on the pvlb.dev forge where we make the **TARDITS** models
(`ml-lab/tardits`: complex/hypercomplex PyTorch LMs) shareable as GGUF and runnable in
llama.cpp - and eventually on Android.

**This file is a map, not the manual.** The harness loads it as instructions and silently
truncates past 65,536 bytes from the tail, so the detail lives in the linked `devops/`
files. New detail goes into a topic file plus a trigger row here, never inline.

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
- The project has an **input box**: `input/` at the root, symlinked to `devops/input/`.
  A change outside the project gets a `note` issue in `ops/t14`; a task needing a fresh
  context gets `NaNs` plus a handoff in the issue body.
- A house-rule change updates both bootcamps in the same pass, or leaves a `bootcamp` issue.

Rules below are project-specific and win over anything on that page. Upstream llama.cpp's
own contributor guide is vendored at [`devops/reference/upstream-AGENTS.md`](devops/reference/upstream-AGENTS.md) -
it applies when touching upstream code (style, comment rules, "do not submit code you do not
understand"), not to our private-fork workflow.

## What this project is

Upstream llama.cpp is a fixed-graph C/C++ inference engine on **ggml**; TARDITS is a research
library of *complex- and hypercomplex-valued* language models (Cayley-Dickson levels C, H, O,
S) plus **RAT**, a linear fast-weight attention with O(1) decode. The port has two tracks:

1. **Conversion (Python, first):** checkpoint + YAML -> GGUF with our arch metadata and
   tensors (complex values as split real/imag f32). GGUF is a container, not a runtime: a
   file is shareable but not runnable until a loader knows the arch.
2. **Runtime (C++/ggml, second):** a `tardits` arch in this fork - a real-valued graph for
   RealGPT, complex-pair ops for HyperFormer, recurrent state for RAT.

Current milestone is **M1 GGUF export**; the live state, roadmap and open questions for
Master are in [`devops/state.md`](devops/state.md). Read it before picking work.

## The contract

- **Precedence.** This file; then `devops/` topic files; then the T14 manual/bootcamp; then
  upstream docs. When two disagree, the higher wins and the lower is fixed in the same pass.
- **Fork discipline.** Never fight upstream: prefer new files and arch code over edits to
  upstream files, keep `git diff upstream/master --stat` reviewable, merge `upstream/master`
  regularly ([`devops/upstream.md`](devops/upstream.md)). Never push to `upstream`; never
  force-push `master`.
- **Evidence, not claims.** Every change is verified by a real command: build line, test
  name, `gguf-dump` output, parity max-abs-diff. Numeric parity needs a documented tolerance.
- **Small steps.** One reviewable change at a time; C++ that does not build is not progress.
- **Log it.** [`devops/state.md`](devops/state.md) for durable facts and decisions;
  [`LOG.md`](LOG.md) for the change record (commands and rollback). A change is not finished
  until recorded and its issue is closed.
- **Issues are the work state.** Open/close the matching issue with the change; label at
  creation ([`devops/workflow.md`](devops/workflow.md)).
- **Signed and pushed.** `dsh <dsh@pvlb.dev>`, GPG-signed, conventional subject, pushed to
  `origin`. A commit that never left the box does not exist for Master
  ([`devops/git.md`](devops/git.md)).
- **No secrets, no big files.** No tokens or keys; no checkpoints, GGUF files or build trees
  in git (`*.pt`, `*.gguf`, `models/` are ignored).
- **Keep this file small** - see the house rule at the bottom.

## Trigger table - read the file your task touches

| If the task touches... | Read |
|---|---|
| repo topology, upstream sync, merge policy, pinned commits, our patch surface | [`devops/upstream.md`](devops/upstream.md) |
| GGUF format, converter, tensor names, metadata, tokenizer mapping, `gguf-py` | [`devops/gguf-bridge.md`](devops/gguf-bridge.md) |
| what TARDITS is, configs, checkpoints, invariants that must survive the port | [`devops/tardits.md`](devops/tardits.md) |
| the C++ runtime: arch registration, graph, complex ops, RAT state, parity tests | [`devops/runtime.md`](devops/runtime.md) |
| building, cmake flags, tests, toolchain, CPU/backend notes | [`devops/build.md`](devops/build.md) |
| Android: NDK cross-build, `llama-server` on device, WhaleDroid integration, quant | [`devops/android.md`](devops/android.md) |
| learning/reading C++, debugging (gdb, sanitizers), ggml layout traps | [`devops/cxx.md`](devops/cxx.md) |
| issues, labels, input box, review flow, LOG format, definition of done | [`devops/workflow.md`](devops/workflow.md) |
| current state, decisions, roadmap, open questions for Master | [`devops/state.md`](devops/state.md) |
| writing or altering upstream llama.cpp code (style, comments, skills) | [`devops/reference/upstream-AGENTS.md`](devops/reference/upstream-AGENTS.md), `skills/*/SKILL.md` |
| identity, signing, remotes, bootstrap, the sandbox git quirk | [`devops/git.md`](devops/git.md) |
| raw recon from 2026-11-11 (TARDITS inventory, upstream anatomy) | [`devops/research/`](devops/research/) |

Fallbacks: [`LOG.md`](LOG.md) (change history), the
[issue list](https://git.pvlb.dev/ml-lab/llama.cpp/issues), and `ml-lab/tardits` docs for
model truth.

## The traps that bite first

- **RealGPT is not Llama.** Default `norm: branch` normalizes the sublayer *output* before the
  residual (`x + ln(sublayer(x))`) and the model has an attention-output bias and an LM-head
  bias. `norm: pre` is close to a Llama block but still not exact. Do not assume a stock arch
  maps - check [`devops/gguf-bridge.md`](devops/gguf-bridge.md) before promising "runs in
  stock llama.cpp".
- **ggml has no complex type.** TARDITS stores `torch.complex64` with a trailing `hyper_dim`;
  the converter stores split real/imag f32 tensors and the graph does real-pair arithmetic.
  Never pretend a tensor is complex at runtime.
- **ggml dims are reversed vs PyTorch** (`ne[0]` is innermost; a `[out, in]` weight is
  `ne = {in, out}`). Most porting bugs are strides/shapes/dtypes, not math.
- **RAT is recurrent.** Decode is a state update, not attention over a KV cache; level >= 4
  is non-alternative, so the parallel scan is invalid and the exact sequential recurrence is
  mandatory ([`devops/tardits.md`](devops/tardits.md)).
- **Char-level tokenizer.** The vocab is built at train time (~65 Shakespeare chars); text
  outside it is unknown. Decide the byte-level move before Android/chat use.
- **Fork merge surface.** Our root `AGENTS.md` replaces upstream's; upstream's guide is
  vendored. Resolve merges by keeping ours at root and refreshing the vendored copy
  ([`devops/upstream.md`](devops/upstream.md)), never by dropping the map.
- **No GPU on this box.** CPU-only, 12 shared cores, no CUDA/ROCm device nodes; be gentle.
- **GGUF is a contract.** Keep our converter additions out of upstream files where possible;
  files we publish must stay readable by stock `gguf-dump`.

## Session protocol

1. Read this map and the trigger row; check the open issues; `git fetch upstream origin`,
   `git status`; read [`devops/state.md`](devops/state.md).
2. Make the smallest reversible change; build and test it ([`devops/build.md`](devops/build.md)).
3. Numeric work: parity against the PyTorch reference, tolerance documented.
4. Update `devops/state.md` when a durable fact changed; append to `LOG.md`.
5. Commit signed as `dsh`, push `origin`, close the issue with the commit reference.
6. New detail -> a `devops/` topic file plus a trigger row here, never inline.

## Repo layout (ours on top of the upstream tree)

```text
AGENTS.md            this map
TARDITS.md           human-facing pitch: what this fork adds, how to try it
LOG.md               change log (newest last)
devops/              our topic files + research/ (raw recon) + input/ (operator drop box)
devops/reference/    vendored upstream AGENTS.md (refreshed on merge)
input -> devops/input/   tracked symlink; contents gitignored
convert_tardits_to_gguf.py   our converter (planned, M1; upstream converter untouched)
...                  upstream llama.cpp tree (src/, ggml/, gguf-py/, conversion/, docs/, tests/)
```

## House rule: keep this file small

The harness feeds this file to the model as session instructions and silently truncates past
65,536 bytes from the tail. New detail goes into a `devops/` topic file with a trigger row
here, never inline. Target: under ~10 KB.
