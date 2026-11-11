# LinA - the RAT research workspace

Upstream research lives in `~/Projects/Deeps/LinA` (Forge repo `ml-lab/LinA`, branch
`master`): the pre-rename RAT prototype, the FineWeb run history, checkpoints and the
experiment log. It is **another project's tree**: read-only from this project. Never edit it,
never run git commands there, never move checkpoints out of it - reference paths.

Raw recon: [`research/lina-notes.md`](research/lina-notes.md). Model semantics:
[`tardits.md`](tardits.md). Converter: [`gguf-bridge.md`](gguf-bridge.md).

## Why it matters here

- **Checkpoints.** `~/Projects/Deeps/LinA/.cache/` holds ~41 `.pt` files, 6.3 GB total,
  including the RAT level-1 runs up to **44.76M params** (`rat_l1_45m`, 12 layers,
  `n_embd 512`, `n_head 64`, `block_size 1024`, ASCII-96 FineWeb vocab) and the
  `hyper_11m` run. Those are the real models we convert and parity-test against.
- **Configs.** `experiments/configs/fineweb/*.yaml` are the exact `ModelConfig`s
  (`rat_l1_45m.yaml`, `rat_l1_33m.yaml`, ..., `hyper_11m.yaml`). Always convert with the YAML
  that produced the checkpoint, not a guessed shape.
- **Vocab.** Char-level, separate from the `.pt`; **the file's char order IS the id order -
  never re-sort it** (the two corpora differ):
  - FineWeb: `~/Projects/Deeps/LinA/.cache/kaggle/prep-out/fineweb/vocab.txt` (96 chars,
    sha256 `01dbc9a4...`): ids 0..94 = `' '`..`'~'` in codepoint order, `'\n'` = **id 95**
    (i.e. `id = ord(c) - 32`, newline special-cased)
  - Shakespeare: `~/Projects/Deeps/LinA/examples/saved/shakespeare/vocab.txt` (65 chars,
    `sorted(set(text))`, `'\n'` = **id 0**)
  Copy the file's chars into the GGUF token list in file order.
- **Findings that shape the port.** `experiments/README.md` (run matrix + losses),
  `docs/findings/rat-state-probe.md` (state capacity, decay horizons, per-layer `|gamma|`),
  `docs/findings/inference-speed.md` (the only fair speed baseline),
  `docs/findings/kaggle-training.md` (big-run recipe), `docs/findings/rat2-rettention.md`.

## RAT2 is on hold - do not port it

`docs/findings/rat2-rettention.md` records the operator decision (2026-10-30): **STOP**, the
block-delta/gate plan had no selection signal. RAT2 is research-artifact only
(`experiments/rat2/`, `.cache/rat2/`). The llama.cpp target is **shipped TARDITS 0.3.0 RAT**
(`arch: rat`, level 1 for the first milestone), not RAT2. Same for `dagorat`/bidirectional:
port notes exist, not shipped, out of scope.

## Facts that change the port (from the research runs)

- **`|gamma|` can exceed 1 in pre-cap checkpoints.** The cap is applied trainer-side after each
  optimizer step (`TrainerConfig.gamma_max`), not at save time, so checkpoints trained before
  the fix can violate it: the 13.5k pre-`#23` 44M file has layer 2 `max|gamma| = 1.0010`
  (carried state ~6e22 over 48k tokens), the 33M 22k seed-1337 run `1.00099`. Our M1 pick
  (`rat2/rat_l1_45m_22k.pt`) is audited at `0.99951`, no over-unit channel. The C++ runtime must
  not assume a unit disc and must not clamp - read the stored values; audit per checkpoint.
- **The training scan drifts from `step`** ([#23](https://git.pvlb.dev/ml-lab/LinA/issues/23)):
  ~8.9e-3 relative state error at T=128 in the level-1 de Moivre branch. Goldens for parity
  must come from the **recurrent `step`/`prefill` reference**, not the training `forward` scan.
- **Decay horizons are short** (mean `|gamma|` .83-.96 => 6-22 tokens): long-range retrieval
  is a known null, so do not benchmark RAT on retrieval; the port's claim is "same outputs
  as PyTorch", not capability.
- **Level-1 only needs stock ggml ops** (see [`runtime.md`](runtime.md)): the first target is
  `rat_l1_45m`-class models; level 2-4 wait for the `cd_mul` kernel.

## How we use it (read-only recipe)

```bash
CKPT=~/Projects/Deeps/LinA/.cache/rat2/rat_l1_45m_22k.pt
CFG=~/Projects/Deeps/LinA/experiments/configs/fineweb/rat_l1_45m.yaml
VOCAB=~/Projects/Deeps/LinA/.cache/kaggle/prep-out/fineweb/vocab.txt

# from the llama.cpp workspace, own venv (see devops/gguf-bridge.md):
cd tardits2gguf && uv run python -c "import torch; print(torch.__version__)"
```

Reference PyTorch generation (for goldens) uses the same checkpoint + YAML with
`tardits` 0.3.0 installed from PyPI in `tardits2gguf/.venv` - the installer is never pointed
at the LinA checkout, so its code cannot drift under us.

## Boundaries

- `mlflow.db`, `notebooks/`, `.uv-cache/`, `.venv/`, `.cache/` are research state - do not
  copy them into this repo.
- If a finding looks load-bearing for the port, index it in a `devops/` topic file and cite
  the LinA path; do not paste whole research docs in.
- Checkpoints are gitignored here (`*.pt`); keep them where they are and pass paths.
