# LinA research workspace - digest for the llama.cpp port

Read-only recon of `/home/pvl/Projects/Deeps/LinA` (git HEAD `fdcce0d`, 2026-11-09). Nothing
was written or git-changed there. `.pt` binaries were **not** opened - the Lead handles those
with torch; everything below comes from docs, configs, MLflow params, run logs, Kaggle output
dirs, MANIFESTs and the prep `meta.json`. Inferences that are not directly documented are
marked *inferred* / *unverified*.

- `LinA` = `/home/pvl/Projects/Deeps/LinA`
- `WS`   = `/home/pvl/Projects/Deeps/llama.cpp`
- Port docs this file updates: [`WS/devops/tardits.md`](../tardits.md),
  [`WS/devops/research/tardits-inventory.md`](tardits-inventory.md),
  [`WS/devops/gguf-bridge.md`](../gguf-bridge.md).

## 0. TL;DR for the Lead

1. **The shipped PyPI `tardits` 0.3.0 is byte-identical to `LinA/src/tardits` HEAD.** Verified
   with `diff -rq` against the cached wheel at
   `WS/.uv-cache/archive-v0/aDqn3GK_TKyfP2nw/tardits/`; only `__pycache__` differs. So LinA
   source is a valid reference for shipped semantics - no version skew to worry about.
2. **Best M1 checkpoint: `LinA/.cache/rat2/rat_l1_45m_22k.pt`** (same bytes as
   `LinA/.cache/kaggle/rat22k-out/rat_l1_45m.pt`), RAT level 1, 512x12, h64, 44.43M params,
   FineWeb ASCII-96 vocab, config `experiments/configs/fineweb/rat_l1_45m.yaml`, val 1.2911 at
   22k, `#23`-clean, audited `max|gamma| = 0.99951` (no over-unit channel), and it is the
   checkpoint behind every published RAT-state-probe/decay number. See section 2.
3. **Lead's hypothesis is confirmed: target shipped RAT v1 level 1.** RAT2/Rettention has no
   model code, no config key and no weights - it is a stopped research study only. The one
   addition: 0.3.0 also ships `ModelConfig.bidirectional` (denoiser-only, generation raises) and
   the `#23` scan fix / `gamma_max` cap; those are part of "v1" now.
4. **Port-plan changes** (for `devops/tardits.md`, section 5): gamma is capped **trainer-side,
   not at save time** (pre-cap checkpoints can have `|gamma| > 1`); RAT has **no**
   `tril`/`rope` buffers; `forward != step` numerically for trained gamma (goldens must come
   from `step` - matches the `AGENTS.md` trap: ~7.8e-3 abs logit at T=16 on the 44M
   checkpoint; docs also report ~3.7e-3 max logit at T=128 and 1.2e-4 relative *state* drift
   on the 22k clean 44M - different quantities, same rule); RAT has no positional offsets at
   all (no RoPE).
5. **`devops/lina.md` (Lead) has two claims this recon contradicts and should fix:** (a) the
   FineWeb vocab is **not** `sorted(set(text))` - it is the policy ASCII order with `'\n'` as
   **id 95**, `' '`..`'~'` as ids 0..94, so copying "sorted order" would corrupt every id;
   (b) the layer-2 `max|gamma| = 1.0010` / ~6e22 state belongs to the **13.5k pre-`#23`**
   44M file (`.cache/kaggle/run-out/rat_l1_45m.pt`), **not** to
   `.cache/rat2/rat_l1_45m_22k.pt`, whose audited `max|gamma|` is 0.99951 with no over-unit
   channel (`docs/findings/rat2-rettention.md` §10.1).
6. **Blocker:** `WS/tardits2gguf/.venv` is empty (`uv sync` not done) and this box has no
   system torch. The uv cache holds a partially unpacked torch 2.15.0
   (`WS/.uv-cache/.tmpV3VBnX/torch`, 679 MB) - see section 7.3.

## 1. Checkpoint inventory

All paths below are under `LinA/`. `colab-checkpoints/` files are hardlinks to the listed
Kaggle output (MANIFEST: `.cache/colab-checkpoints/MANIFEST.txt`).

| checkpoint (LinA path) | bytes | model | shape (n_embd x n_layer, h) | params | val | provenance / config | status |
|---|---:|---|---|---:|---:|---|---|
| `.cache/rat2/rat_l1_45m_22k.pt` = `.cache/kaggle/rat22k-out/rat_l1_45m.pt` | 177,813,984 | RAT L1 | 512x12, h64 (hs 8) | 44,433,920 | **1.2911** (22k) | `fineweb/rat_l1_45m.yaml`, lr 3e-4, batch 4 x block 1024, run `rat-l1-45m-512x12-h64-b1024` | **#23-clean, no gamma>1 (0.99951), RAT2-probe checkpoint** |
| `.cache/colab-checkpoints/rat_l1_45m.pt` = `.cache/kaggle/rat-lr1e4-out/rat44_lr1e4_28k.pt` | 177,815,049 | RAT L1 | 512x12, h64 | 44,433,920 | 1.2675 (26.5k, timeout) | `fineweb/rat44_lr1e4_28k.yaml`, lr 1e-4, 28k planned | cap active (Nov 7), no published gamma/probe audit |
| `.cache/kaggle/run-out/rat_l1_45m.pt` | 177,813,984 | RAT L1 | 512x12, h64 | 44,433,920 | 1.3475 (13.5k) | first matched-pair run, Oct 29 | **pre-`#23` scan, do not use for parity** (*inferred* from timestamp + log, not MANIFEST) |
| `.cache/colab-checkpoints/rat_l1_33m.pt` = `.cache/kaggle/rat33m-out/rat_l1_33m.pt` | 133,557,997 | RAT L1 | 512x9, h64 | 33,374,720 | 1.2540 (22k) | `fineweb/rat_l1_33m.yaml`, lr 3e-4 | **one channel `\|gamma\|=1.00099` (L2), pre-cap snapshot** |
| `.cache/kaggle/rat33m-s1338-out/rat_l1_33m_s1338.pt` | 133,558,969 | RAT L1 | 512x9, h64 | 33,374,720 | 1.2902 (22k) | `rat_l1_33m_s1338.yaml`, seed 1338 | max `\|gamma\|` 0.99815 |
| `.cache/kaggle/rat33-34k-out/rat33_lr3e4_s1337_34k.pt` | 133,559,843 | RAT L1 | 512x9, h64 | 33,374,720 | **1.2357** (34k) | `fineweb/rat33_lr3e4_34k.yaml`, lr 3e-4, cap active | best RAT quality; no published gamma audit |
| `.cache/kaggle/rat33-34k-out/rat33_lr3e4_s1338_34k.pt` | 133,559,843 | RAT L1 | 512x9, h64 | 33,374,720 | 1.2364 (34k) | same, seed 1338 | same |
| `.cache/colab-checkpoints/rat_l1_22m.pt` = `.cache/kaggle/rat22m11m-out/rat_l1_22m.pt` | 88,399,213 | RAT L1 | 416x9, h52 | 22,085,024 | 1.3038 (22k) | `fineweb/rat_l1_22m.yaml`, lr 3e-4 | width anomaly (worse than 11M); max `\|gamma\|` 0.9956 |
| `.cache/kaggle/rat33-22-out/rat22_lr1e4_22k.pt` | 88,400,087 | RAT L1 | 416x9, h52 | 22,085,024 | 1.3199 (22k) | lr 1e-4 control | wrong-LR control, not a candidate |
| `.cache/kaggle/rat22m11m-out/rat_l1_11m.pt` | 45,013,805 | RAT L1 | 296x9, h37 | 11,238,824 | 1.2684 (22k) | `fineweb/rat_l1_11m.yaml`, lr 3e-4 | small + strong; max `\|gamma\|` 0.9988 |
| `.cache/kaggle/11m-mlflow-out/rat11m_mlflow.pt` | 45,014,355 | RAT L1 | 296x9, h37 | 11,238,824 | 1.2845 (22k) | data-order-fix rerun, MLflow run `1ebb6aed...` | MLflow params present |
| `.cache/colab-checkpoints/real_48m.pt` = `.cache/kaggle/lr-low-out/real48_lr1e4_36k.pt` | 242,006,597 | **RealGPT L0** | 576x12, h16 | 47,907,744 | 1.2485 (36k) | `real48_lr1e4_36k.yaml`, lr 1e-4 | arch `real` - **not the M1 target** |
| `.cache/kaggle/run-out/real_48m.pt` | 242,005,589 | RealGPT L0 | 576x12, h16 | 47,907,744 | 1.5523 (22k) | first pair, lr 3e-4 | old |
| `.cache/kaggle/rat-lr1e4-out/real48_lr1e4_s1338_36k.pt` | 242,007,369 | RealGPT L0 | 576x12, h16 | 47,907,744 | 1.2225 (36k) | seed 1338 | old baseline comparison |
| `.cache/kaggle/hyper-h8-out/hyper_11m_h8_lr3e4_dofix.pt` | 82,661,214 | HyperFormer L1 | 296x9, h8 (hs 37) | 11,201,528 | **1.2950** (22k) | `fineweb/hyper_11m.yaml` + data-order fix, MLflow-less | **best hyper checkpoint** |
| `.cache/kaggle/hyper-h8-out/hyper_11m_h8_lr5e4_dofix.pt` | 82,661,214 | HyperFormer L1 | 296x9, h8 | 11,201,528 | 1.3128 (22k) | same, lr 5e-4 | worse LR |
| `.cache/kaggle/hyper-h37-out/hyper_11m_h37_{lr3e4,lr5e4}.pt` | 82,660,205 each | HyperFormer L1 | 296x9, h37 (hs 8) | 11,201,528 | - | `hyper_11m_h37_*.yaml` | **OOM exit=1, do not trust** |
| `.cache/kaggle/ratl2-hyper11m-out/hyper_11m.pt` | 82,658,251 | HyperFormer L1 | 296x9, h8 | 11,201,528 | 1.3381 (22k) | `fineweb/hyper_11m.yaml`, pre-dofix | pre-data-order-fix |
| `.cache/kaggle/ratl2-hyper11m-out/rat_l2_13m.pt` | 51,821,869 | **RAT L2** | 224x9, h28 | 12,941,600 | 1.3813 (18k, cancelled) | `fineweb/rat_l2_13m.yaml` | level 2 -> `cd_mul`, **not M1** |
| `.cache/kaggle/real11m-rat6m-out/rat6m.pt` | 25,939,587 | RAT L1 | 224x9, h28 | 6,472,928 | 1.3669 (22k) | `fineweb/rat_l1_6m.yaml` | smallest real RAT; weak |
| `.cache/kaggle/real11m-rat6m-out/real11m.pt` | 82,288,100 | RealGPT L0 | 320x9, h8 | 11,126,816 | 1.2903 (22k) | `fineweb/real_11m.yaml` | real control |
| `.cache/kaggle/old-c3852df-out/old_rat11m.pt` | 45,013,421 | RAT L1 | 296x9, h37 | ~11.2M | 1.3703 (22k) | old `c3852df` root-`model.py` tree (Sep 20) | **legacy config class path, will not unpickle as-is** |
| `.cache/rat2/probe_22k_L128.pt` | 313,848,785 | - | - | - | - | probe artifact: dict of per-block state deltas | **not a model checkpoint** |
| `.cache/rat2/{capacity,retrieval}_22k_L128.*` | KBs | - | - | - | - | probe outputs (JSON/MD/PNG) | not models |
| `examples/saved/shakespeare/rat_l1_h21_5k.pt` | 3,361,999 | RAT L1 | 84x8, h21 (hs 4) | 828,324 | 1.6849 (5k) | `shakespeare/final/rat_l1_h21.yaml`, block 128, vocab 65 | **great converter smoke fixture** |
| `examples/saved/shakespeare/rat_l1_h21_d03_5k.pt` | 3,362,579 | RAT L1 | 84x8, h21 | 828,324 | 1.6790 (5k) | `rat_l1_h21_d03.yaml` | smoke fixture |
| `examples/saved/shakespeare/rat_l2_h16_l5[_d03]_5k.pt` | 2,516,841 / 2,517,217 | RAT L2 | 64x5, h16 | 621,504 | 1.6778 / 1.6585 | `rat_l2_h16_l5*.yaml` | level 2 smoke only |
| `examples/saved/shakespeare/{real_baseline,real_pre_5k}.pt` | 4,151,467 / 4,151,303 | RealGPT L0 | 96x8, h6 | 899,681 | 1.6280 / 1.6356 | `real_baseline.yaml` / `norm/real_pre_5k.yaml` | real family smoke |
| tiny/smoke (`.cache/tiny_rat.pt`, `.cache/smoke_rat.pt`, `.cache/fineweb-test/tiny*.pt`, `.cache/hypercheck/old.pt`) | 15-165 KB | toy | - | - | - | test fixtures | test only |

Notes:
- `params` are the values printed by the runs / MLflow (`num_params`); complex params are counted
  as 2 real floats. The MANIFEST's "44.76M" for the 44M arm is a stale label; the run log and
  MLflow both say **44,433,920**.
- Everything >= 22M in this table is **FineWeb ASCII-96 (vocab 96)**; the `examples/saved/
  shakespeare/*` set is **65-char Shakespeare (vocab 65)**. See section 3.
- `mlflow.db` / `mlruns/` contain only the newer runs; the `*-out/mlruns` dirs carry the exact
  params for 11M/rat33 lr1e4/real48/34k (see `.cache/kaggle/*/mlruns/*/*/params/`).

## 2. Best M1 candidate (decision + rationale)

**Primary: `LinA/.cache/rat2/rat_l1_45m_22k.pt`** - RAT L1, `n_embd=512`, `n_layer=12`,
`n_head=64`, `head_size=8`, `block_size=1024`, `vocab_size=96`, `dropout=0.1`,
`norm="branch"`, `bidirectional=False`; 44,433,920 real floats (~169.5 MiB f32; ~85 MiB f16 GGUF).

Why this one:
- **Known config in four independent places:** the checkpoint's own `config` pickle, MLflow
  params (`num_params=44433920`, dims, `vocab_size=96`), the shipped YAML
  `experiments/configs/fineweb/rat_l1_45m.yaml`, and `experiments/rat2/GATE_SPEC.md` §1
  (which prints the exact `ModelConfig`).
- **Known vocab, pinned by hash:** ASCII-96 policy; `vocab.txt` sha256
  `01dbc9a4...` (section 3). Vocab is external to the `.pt`, so it has to be pinned anyway.
- **Numerically cleanest:** `#23`-clean scan (state drift vs `step` 1.2e-4) and the only 44M
  checkpoint with a published gamma audit: `max|gamma| = 0.99951`, **zero** channels > 1
  (`docs/findings/rat2-rettention.md` §10.1). The two other 44M files are the pre-`#23` 13.5k
  checkpoint and the 26.5k lr1e4 variant (better val 1.2675, but no audit).
- **Published reference numbers** for the C++ state/decay path: mean `|gamma|` 0.791-0.933,
  decay horizon 4.8-14.9 tokens, history share 4.56 %/0.37 % at L=128/512
  (`docs/findings/rat-state-probe.md`). These make a real C++ vs Python parity test possible.
- **All stock ops:** level 1 = complex pairs only; no de Moivre scan needed in C++ (use the
  recurrence), no `cd_mul` table, no GyRoPE.

Honest caveat: 12 layers x 512 is the largest RAT candidate; a CPU forward at T=44 is still a
few seconds, so it is fine for goldens, but the tiny shakespeare fixture is faster for the
converter smoke loop.

**Alternates, in order:**

| use | checkpoint | why |
|---|---|---|
| fast converter/golden loop | `.cache/kaggle/rat22m11m-out/rat_l1_11m.pt` (11.24M, 296x9 h37, val 1.2684, max `\|gamma\|` 0.9988, `fineweb/rat_l1_11m.yaml`) | 1/4 the cost, same vocab, still a good model |
| best RAT quality | `.cache/kaggle/rat33-34k-out/rat33_lr3e4_s1337_34k.pt` (33.37M, val 1.2357) | latest + best, cap active; **audit gamma first** (the 22k 33M had one over-unit channel) |
| hyper family companion | `.cache/kaggle/hyper-h8-out/hyper_11m_h8_lr3e4_dofix.pt` (HyperFormer L1, 296x9 h8, val 1.2950, `fineweb/hyper_11m.yaml`) | the only hyper path with a good checkpoint; needed for M3 |
| tiny smoke fixture | `examples/saved/shakespeare/rat_l1_h21_5k.pt` (0.83M, block 128, vocab 65) | fastest end-to-end converter/tokenizer test |

**Do not use for M1:** `real_48m` (arch `real`; Master has moved the focus to hyper + RAT),
`rat_l1_22m` (worse than the 11M), `rat_l2_13m` (level 2 -> non-stock `cd_mul` path), the 13.5k
pre-`#23` 44M, the OOM'd h37 hyper files, or any `.cache/rat2/probe_*.pt` artifact.

## 3. Vocab and data paths

The vocab is **always separate from the `.pt`**: the trainer writes/reads
`data.vocab_save_path`; the checkpoint stores only `model_state_dict` + `ModelConfig` (so the
`.pt` implies `vocab_size` but not the id -> char mapping). `tgen` needs `-c <yaml>` (or `-a`)
plus `--vocab`/`data.vocab_save_path`.

| family / corpus | vocab file (LinA) | size | order | dataset |
|---|---|---:|---|---|
| FineWeb (all 11M-48M + hyper) | `.cache/kaggle/prep-out/fineweb/vocab.txt` | 96 chars, 96 bytes, sha256 `01dbc9a42e2c64d4ecbeb1925bebffadb1c1174a3f6695a3897853cb1135e7b7` | **policy**: ids 0..94 = `' '`(0x20)..`'~'`(0x7E) in codepoint order, id 95 = `'\n'` | FineWeb `sample-10BT` rev `9bb295d...`, 1.0B chars, doc-hash split |
| same bytes at | `.cache/fineweb-test/out*/vocab.txt`, `.cache/colab-rat11m/vocab.txt`, `.cache/niah/vocab.txt` | 96 | identical sha256 | test/colab copies |
| Shakespeare (0.6-0.9M) | `examples/saved/shakespeare/vocab.txt` | 65 chars, sha256 `a2b8d01246933c09...` | `sorted(set(text))`: id 0 = `'\n'`, ... id 64 = `'z'` | `examples/data/shakespeare.txt`, 80/20 **text** split |

Consequences for the converter/tokenizer:
- `id = ord(c) - 32` for printable ASCII, `id = 95` for newline, **FineWeb only**. This is *not*
  `sorted(set(text))`: newline is **last** (95), whereas Shakespeare has it **first** (0).
  `devops/gguf-bridge.md`'s "sorted-ASCII order, may start with `\n`" is Shakespeare-only and
  must be corrected for the FineWeb path.
- Vocab file format is raw concatenation, one char per byte/id, no separators, no trailing
  newline byte beyond the `'\n'` vocabulary entry itself (FineWeb: 95 printable + `'\n'` = 96
  bytes). `gen.py` does `chars = list(open(...).read())`, `stoi = {ch: i}`.
- FineWeb corpus (local copies of what the Kaggle kernels mounted):
  - `.cache/kaggle/prep-train/fineweb/train.bin` - 1,960,450,732 B = 980,225,366 uint16 ids,
    sha256 `4342011b243bc604...`
  - `.cache/kaggle/prep-out/fineweb/val.bin` - 39,555,464 B = 19,777,732 uint16 ids,
    sha256 `e97e717d41edf9ea...`; full provenance in `.cache/kaggle/prep-out/fineweb/meta.json`
    (dataset revision, license ODC-By, dedupe, per-dump counts, doc gates).
- No BOS/EOS/UNK/PAD in either vocab; unseen chars raise in Python.

## 4. Research-only vs shipped (RAT2, dagoRAT, probes, Kaggle, speed)

Verified against the shipped wheel's file list (`gen.py`, `train.py`,
`models/{base,hyper,rat,real,registry}.py`, `modules/{base,core,logging,trainer}.py`; no
`experiments/`):

| topic | where it lives | shipped? | port relevance |
|---|---|---|---|
| RAT v1 (`Rattention`, `forward`/`step`/`prefill`, `_decay_add`) | `src/tardits/models/rat.py` | **yes** | **the M1/M4 target** |
| `bidirectional` RAT | `ModelConfig.bidirectional` + symmetric kernel in `forward` | **yes (flag)** | denoiser-only; `step`/`prefill`/`generate` raise `ValueError`. Write `tardits.bidirectional` metadata, reject in C++ generation |
| `gamma_max` cap | `TrainerConfig.gamma_max=1.0`, `Trainer._cap_gamma` after each optimizer step | **yes** (commit `acd75ad`, 2026-10-29) | no runtime clamp; audit checkpoints instead (section 5) |
| chunked inference prefill (`RAT.prefill`, `_prefill_chunk_size`) | `src/tardits/models/rat.py` | **yes** | a Python speed helper; C++ must use the exact recurrence, not the scan/chunk math |
| **RAT2 / Rettention** (state-delta DB, memory gate, anti-decay) | `experiments/rat2/{memory_gate,capacity,retrieval,synthetic,GATE_SPEC}`, `docs/findings/rat2-*.md` | **no** | **stopped** (operator decision 2026-10-30). No config key, no tensors, no checkpoints. Do not port |
| RAT state probe (decay audit) | `experiments/rat2/probe.py`, `docs/findings/rat-state-probe.md` | **no** | reuse *offline* to audit checkpoints (gamma > 1, horizons) |
| dagoRAT bidirectional adapter | external digest `docs/findings/dagorat-bidirectional.md` (`devops/input/...`) | **no** (only the flag above came from it) | no code to port; loss!=samples warning |
| Kaggle training infra (quota, secrets, kernels) | `docs/findings/kaggle-*.md`, `notebooks/` | **no** | provenance only: every FineWeb checkpoint came from Kaggle T4 kernels |
| inference-speed benchmarks | `benchmarks/bench_inference.py`, `docs/findings/inference-speed.md` | **no** (benchmarks not in wheel) | expectations only: L1 decode flat (~317-363 tok/s CPU at 0.83M; 57-102 tok/s CPU for 33-44M), RAT L2 ~3x slower, end-to-end crossover ~512 tokens |

**Verdict: target shipped RAT v1 level 1 (confirm).** RAT2 cannot be an M1 target - it has no
weights and no model code. Challenge only the framing "RAT v1 = original": 0.3.0 includes the
`#23` scan fix, `gamma_max` and `bidirectional`, so it is LinA HEAD, not the older paper code.

## 5. Corrections / nuance for `devops/tardits.md` invariants

The Lead was editing `tardits.md` while this recon ran; several points below are already fixed
there (gamma stored as trained, `step` goldens, RAT2 on hold). Treat this as the verified delta
list, not a claim about the current wording.

| current/assumed statement | evidence in 0.3.0 | correction |
|---|---|---|
| "`gamma` is ... capped at **save time** - do not renormalize" (still in the RAT paragraph) | `Trainer._cap_gamma` runs **after each optimizer step** (`TrainerConfig.gamma_max=1.0`); `save_checkpoint` does no cap | cap is trainer-side. **Pre-cap checkpoints can violate it:** 33M 22k seed 1337 `max\|gamma\|=1.00099` (L2), pre-`#23` 44M `1.00097`. Do not clamp at load; **audit per checkpoint** (probe), and for long-context/8k+ work reject over-unit checkpoints. The 22k 44M clean checkpoint is safe (0.99951) |
| "persistent buffers: `blocks.i.sa.tril` (all families) and `blocks.i.sa.rope.t` (hyper); drop them" (still in the Checkpoints section) | RAT `Rattention` has **no** `tril` and **no** `rope` (no buffers at all). `tril` exists in real/hyper; `rope.theta`/`axis_params` in hyper | RAT checkpoints carry **only parameters**; nothing to drop. Real/hyper drop-list unchanged |
| "RAT `forward == step`" (invariant 1; exact equality in Python?) | level 1-3 `forward` uses the de Moivre prefix scan; `step`/`_decay_add` is the exact recurrence. Probe measured state drift **1.2e-4** (22k clean 44M), 2.1e-4 (33M), 8.9e-3 (pre-`#23`); Lead measured 7.83e-3 abs logit at T=16 | keep the port invariant (both C++ paths use `_decay_add`), but **goldens are the recurrence**; do not demand bit-parity between PyTorch `forward` and C++ |
| "level 1 has a cheaper `gamma**t` branch for training" (LinA `model-internals.md`; do not carry this into the port docs) | that shortcut was the `#23` bug and is removed; 0.3.0 `_compute_gamma_powers` (r^t/`cos`/`sin`, `r.clamp(min=1e-4)` for the inverse) is the stable de Moivre path for L1-L3; `_scan_chunk_size = max(8, min(block_size, 128, 25/log10(1/min\|gamma\|)))` | scan is training/prefill-only, chunked; C++ needs neither |
| scale `= 1/sqrt(n*hs)` | `Rattention.scale = ((2**level) * head_size) ** -0.5` | exact: `1/sqrt(2^level * head_size)`; level 1 = `1/sqrt(2*hs)` |
| gamma "full hs x hs rotor per head" | stored 6-D `[1, n_head, 1, head_size, head_size, hyper_dim]` complex64; recurrence uses `gamma.squeeze(2)` -> `[1,H,hs,hs,hd]`; GGUF target `[hd,hs,hs,H]` | note the squeeze(2) axis; shape check in converter must use the 6-D checkpoint shape |
| state layout `[H, hs, hs, hd]` per layer | `RAT.init_states`: `[B, n_head, head_size, head_size, hyper_dim]` complex64; size law `n_head*hs^2 = n_embd*hs` complex/layer (4096 at 512/64 = 393 KB fp32 for all 12 layers) | correct; add the exact `[B,H,hs,hs,hd]` form |
| (not stated) RAT positional offsets | `Rattention.step(x, state, pos)` ignores `pos`; GyRoPE is commented out in `rat.py` | **RAT has no positional offsets/RoPE**; prefill and decode are position-free. Nothing to map in GGUF |
| (not stated) long context | decay horizon 4.8-14.9 tokens at 45M; block delta = suffix packet; RAT2 stopped | `block_size` is `n_ctx_train`; parity scope should be <= block_size. Do not claim long-context retrieval |
| FineWeb tokenizer metadata (`gguf-bridge.md`) | ASCII policy vocab, `'\n'` = id 95, not sorted | fix the tokenizer section for the FineWeb path; Shakespeare keeps `sorted(set)`, `'\n'`=0 |

Offsets (the task's item 4): there are **no offsets** in the RAT path - no RoPE, no position
table, only the temporal index implicit in the recurrence. The only "offset-like" detail is
`gamma.squeeze(2)` above.

## 6. Checkpoint loading facts

**Format / class paths**
- `torch.save({"model_state_dict": ..., "config": <ModelConfig>})`; load with
  `torch.load(path, map_location="cpu", weights_only=False)` (0.3.0's
  `LMCoreMixin.load_from_checkpoint` does exactly this; torch >= 2.6 defaults
  `weights_only=True`, so pass it explicitly). Pickle = trusted local files only.
- `config` is `tardits.models.base.ModelConfig` for **every modern checkpoint**: all Kaggle
  source snapshots (`.cache/kaggle/tardits-src-v3..v6/LinA-src.tar.gz`) import
  `from tardits.models.base import ModelConfig`, and the shipped 0.3.0 wheel == LinA HEAD.
- **Legacy:** the Sep-2026 `c3852df` tree (`old_rat11m.pt`) imported
  `from tardits.modules.conf import ModelConfig` (file deleted 2026-10-20, commit `706a387`).
  Unpickling raises `ModuleNotFoundError: tardits.modules.conf`. Shim before `torch.load`:
  ```python
  import sys, types
  from tardits.models.base import ModelConfig
  m = types.ModuleType("tardits.modules.conf"); m.ModelConfig = ModelConfig
  sys.modules["tardits.modules.conf"] = m   # then torch.load(..., weights_only=False)
  ```
- `config` is the **model** config only - `TrainerConfig` (lr, steps, `gamma_max`, seed) is not
  in the `.pt`; it comes from the YAML/report/MLflow. `arch` is **not** stored either - level-1
  `hyper` and `rat` share HyperLinear key names (`..._proj.linear.weight`), so the arch must be
  passed explicitly.
- Strict `load_state_dict` is fine for all current RAT checkpoints: RAT has no buffers and the
  module attribute names are unchanged since the `LinA` rename (`block.sa`). A missing/unexpected
  key means a legacy or corrupted file, not a config choice. Old (pre-2026-10-20) configs lack
  `bidirectional`; pickle reconstructs via `__dict__` and the dataclass default applies (False).
- `load_from_checkpoint` does **not** call `.eval()` - call `model.eval()` before forward
  (dropout is training-only, but be explicit).
- Do not load `.cache/rat2/probe_*.pt` as models - they are probe dicts (`D`, `S_start`,
  `q_end`, `gamma`, `block_len`, `ids`, `config`, ...).

**Known-broken / do-not-use**
- `old_rat11m.pt` - legacy `tardits.modules.conf` class path (needs shim) and old root-model code.
- `hyper_11m_h37_{lr3e4,lr5e4}.pt` - runs exited 1 with CUDA OOM; checkpoints are suspect.
- `.cache/kaggle/run-out/rat_l1_45m.pt` - 13.5k step, pre-`#23` training scan (8.9e-3 drift);
  not a parity reference.
- The 33M 22k seed-1337 checkpoint has one `|gamma| = 1.00099` channel (layer 2, head 44,
  state (6,3)): valid weights, but long-context state grows (1.63e23 after 48k tokens) - flag in
  the GGUF metadata / do not use for long-context parity.

## 7. Reproducing the M1 goldens (exact recipe)

### 7.1 Inputs (all read-only, outside WS)

| input | path |
|---|---|
| checkpoint | `LinA/.cache/rat2/rat_l1_45m_22k.pt` (alias `LinA/.cache/kaggle/rat22k-out/rat_l1_45m.pt`, same bytes) |
| config (documentation) | `LinA/experiments/configs/fineweb/rat_l1_45m.yaml` - authoritative dims are the checkpoint's own `config` |
| vocab | `LinA/.cache/kaggle/prep-out/fineweb/vocab.txt` (sha256 `01dbc9a4...`) |
| data (optional real slice) | `LinA/.cache/kaggle/prep-out/fineweb/val.bin` (uint16) |

Config to assert: `ModelConfig(level=1, block_size=1024, vocab_size=96, n_head=64,
n_embd=512, n_layer=12, dropout=0.1, norm="branch", bidirectional=False)`; expected
`trainable parameters: 44433920`; arch `rat`; vocab size 96; checkpoint val 1.2911 @ 22k.

### 7.2 Golden prompt / token ids

FineWeb mapping: `id = ord(c) - 32`, newline `= 95`. Use this fixed ASCII prompt (44 tokens,
all in vocab, exercises space/upper/lower/punctuation):

```
"The quick brown fox jumps over the lazy dog."
ids = [52,72,69,0,81,85,73,67,75,0,66,82,79,87,78,0,70,79,88,0,74,85,77,80,83,0,79,86,69,82,0,
       84,72,69,0,76,65,90,89,0,68,79,71,14]
```

Optional "real corpus" prompt, first 32 uint16 ids of `val.bin` (decodes to `"| || |\nIn Case You
Aren't Hibern"`):
`[92,0,92,92,0,92,95,41,78,0,35,65,83,69,0,57,79,85,0,33,82,69,78,7,84,0,40,73,66,69,82,78]`.
A shorter T (e.g. 32) is fine and faster; anything <= `block_size` is in-distribution.
For a like-for-like check against the Lead's measured scan drift (`AGENTS.md` trap: ~7.8e-3 abs
logit at T=16 on the 44M checkpoint) use the first 16 prompt ids:
`[52,72,69,0,81,85,73,67,75,0,66,82,79,87,78,0]`.

### 7.3 Environment (blocker to resolve first)

- `WS/tardits2gguf/` is the intended work env (`pyproject.toml`: `tardits>=0.3.0`; lock pins
  `tardits 0.3.0` from PyPI and `torch 2.15.0`, manylinux x86_64 wheel ~539 MB). Its `.venv`
  is **empty**.
- **Likely lock/pyproject mismatch:** `pyproject.toml` declares
  `[tool.uv.sources] torch = [{index = "pytorch", marker = "sys_platform == 'linux'"}]`, but
  `uv.lock` still resolves `torch` from `pypi.org/simple` and has no `sys_platform` resolution
  fork (only `python_full_version` markers). On linux `uv sync --locked` will probably refuse
  with "lockfile needs to be updated"; use `uv lock && uv sync` (not `--locked`) or drop the
  override, and point the cache inside the workspace:
  `UV_CACHE_DIR=$PWD/../.uv-cache uv ...` (the system uv cache `~/.cache/uv` is not writable
  from the sandbox - verified: `uv lock --check` failed with "Read-only file system").
- No system torch on this box. uv 0.13.7 is present; the uv cache already has the `tardits`
  0.3.0 wheel (`.uv-cache/archive-v0/aDqn3GK_TKyfP2nw/`) and a partially unpacked torch 2.15.0
  (`.uv-cache/.tmpV3VBnX/torch`, 679 MB) from an interrupted sync. The torch manylinux wheel
  itself is not in the wheel cache (only a `.lock` stub), so the sync needs network to
  `files.pythonhosted.org`/`download.pytorch.org` unless the layer is completed from the
  `.tmp` tree.
- Converter runs need `PYTHONPATH=WS/gguf-py`; goldens only need `tardits`+`torch`.

### 7.4 Command (step path = semantic reference; `forward` = training scan)

```bash
cd /home/pvl/Projects/Deeps/llama.cpp/tardits2gguf
uv lock && UV_CACHE_DIR=$PWD/../.uv-cache uv sync   # see 7.3 (lock is stale)
.venv/bin/python - <<'PY'
import torch
from tardits.models.rat import RAT

CKPT  = "/home/pvl/Projects/Deeps/LinA/.cache/rat2/rat_l1_45m_22k.pt"
VOCAB = "/home/pvl/Projects/Deeps/LinA/.cache/kaggle/prep-out/fineweb/vocab.txt"
prompt = "The quick brown fox jumps over the lazy dog."

chars = list(open(VOCAB).read())
assert len(chars) == 96 and chars[95] == "\n"
ids = torch.tensor([[ord(c) - 32 if c != "\n" else 95 for c in prompt]])  # [1,44]
assert ids.shape == (1, 44) and ids.max().item() == 95 and ids.min().item() >= 0

ck = torch.load(CKPT, map_location="cpu", weights_only=False)
cfg = ck["config"]
print("checkpoint config:", cfg)
assert (cfg.level, cfg.n_embd, cfg.n_head, cfg.n_layer, cfg.block_size, cfg.vocab_size) \
       == (1, 512, 64, 12, 1024, 96)

model = RAT(cfg)                      # arch is NOT in the pickle; RAT by decision
model.load_state_dict(ck["model_state_dict"], strict=True)   # RAT has no buffers
model.eval()
print("trainable parameters:", model.get_num_params())        # expect 44433920

with torch.no_grad():
    # (a) PyTorch training path (de Moivre scan): what training computed, NOT a golden
    logits_scan, _ = model(ids)                              # [1,44,96]
    # (b) recurrent reference: what the C++ prefill/decode must reproduce
    states = model.init_states(1, torch.device("cpu"))
    lg = None
    for pos in range(ids.shape[1]):
        lg, states = model.step(ids[:, pos:pos + 1], states, pos)
    logits_step = lg                                           # [1,1,96] (last position)
    drift = (logits_scan[:, -1] - logits_step[:, 0]).abs().max().item()
    print("max|forward - step| logits:", drift)                # ~1e-3..8e-3; do not demand 0

torch.save({"ids": ids, "logits_scan": logits_scan, "logits_step": logits_step,
            "config": cfg, "checkpoint": CKPT, "vocab": VOCAB},
           "/tmp/tardits_m1_rat45m_goldens.pt")             # keep out of git
PY
```

Notes for acceptance:
- M1 (GGUF) self-check is **exact**: every complex tensor is written as `.real`/`.imag` f32 and
  read back bit-identical (compare names/shapes/values against the split state dict).
- M2/C++ parity tolerance starts at ~1e-4 relative for the **recurrence** path. Never use
  `forward` (scan) as the golden: measured scan-vs-step drift is ~7.8e-3 abs logit at T=16 on
  the 44M checkpoint (`AGENTS.md`), ~3.7e-3 max logit at T=128 (docs), 1.2e-4 relative *state*
  (22k clean 44M probe). Document whichever tolerance you adopt.
- Tokenizer check: `llama-tokenize` round trip for 96 tokens; newline must be id 95 (FineWeb),
  not 0 (Shakespeare).

## 8. Open items for the Lead

1. **Target choice:** RAT L1 (this file's recommendation) vs HyperFormer L1 first - both are
   level 1 / stock ops; `state.md` still says "a RealGPT checkpoint" for M1 acceptance, which
   should change to RAT/hyper per Master's focus.
2. **Which 44M variant is canonical:** 22k clean (1.2911, audited, probe artifacts) for first
   goldens; switch to the 26.5k lr1e4 file (1.2675) only after a gamma audit of it.
3. **Torch env:** `tardits2gguf/.venv` is empty and `uv.lock` looks stale vs the `[tool.uv.sources]`
   torch index - run `uv lock && uv sync` with `UV_CACHE_DIR` pointed inside the workspace (the
   system uv cache is not writable here; `uv lock --check` already failed "Read-only file
   system"). Only then does the goldens recipe in 7.4 run.
4. **Gamma audit** of the 34k 33M checkpoints before they are used for long-context claims.
5. **gguf-bridge tokenizer section** needs the FineWeb vs Shakespeare vocab-order split, and
   `tardits.md` invariants the corrections from section 5.
6. **`devops/lina.md` (Lead) needs two fixes** (section 0.5): FineWeb vocab order is policy
   ASCII (`\n`=95), not `sorted(set(text))`; and the layer-2 `|gamma|>1` / 6e22 state belongs
   to the 13.5k pre-`#23` 44M file, not the 22k clean checkpoint used for goldens.
