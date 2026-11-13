# Colab training pipeline (dsh-colab)

Training a real hypercomplex checkpoint happens on Colab, not on t14. The proven workflow is
the ops/t14 [[Colab Quickstart]]: session + one Drive consent, bundle/upload, attached long
exec, per-unit evidence on Drive, stop the session at the end. This file is the project
instantiation.

## Scripts (`tardits2gguf/colab/`)

| file | purpose |
|---|---|
| `prepare_tokens.py` | stream FineWeb, tokenize with a HF tokenizer into a flat uint16 `.npy` (+ manifest json) |
| `train_hyper.py` | self-contained training loop: HyperFormer (any CD level), AdamW, warmup+cosine, grad clip, Drive checkpoint every N seconds, periodic greedy samples, jsonl log |
| `run_remote.py` | orchestrator: tokenize if `TOKENS_FILE` is missing, then train; all params via env vars |

`TOKENS`, `LEVEL`, `N_EMBD`, `N_HEAD`, `N_LAYER`, `BLOCK`, `BATCH`, `LR`, `MAX_TOKENS`,
`OUT_DIR`, `TOKENS_FILE`, `TOKENIZER_ID`, `CKPT_EVERY_S`, `SAMPLE_EVERY_S` are read by
`run_remote.py`; the kernel keeps env vars across execs, so pass the full set every time.

## Drive layout

```
MyDrive/tardits/
  runs/<run>/ckpt.pt         # model + optimizer + step + tokens_seen (atomic, resumable)
  runs/<run>/train.jsonl     # one JSON per log event (loss, tok/s, ckpt, samples)
  runs/<run>/samples.txt     # greedy sample every SAMPLE_EVERY_S seconds
  runs/<run>/manifest.json   # model config, params, tokenizer, tokens
  runs/<run>/DONE            # written when MAX_TOKENS is reached
```

`ckpt.pt` is the only thing needed to convert later: `--tokenizer-dir build/tokenizers/smollm2`
for the SmolLM2 tokenizer. Local checkpoint copy: `models/tardits/<run>.pt` (gitignored).

## Current run (2026-11-12): `hyper-l2-smollm2-e1`

- HyperFormer level 2 (quaternion), C=160, H=8 (hs=20), 6 layers, block 512, batch 12,
  lr 6e-4 warmup 400 steps, 49.36M params, 200M token corpus (FineWeb `sample-10BT`,
  SmolLM2 tokenizer vocab 49152), 300M token budget.
- T4: ~6.5-7.0k tok/s in fp32; loss 10.5 at step 20 -> 5.9 at step 1300 -> **5.6 at step 2180**
  (13.4M tokens). First word-level samples around step 1300; the first collected checkpoint
  (step 979) already converts and speaks through `llama-completion` (4.8e-6 parity).

## Final run result (2026-11-13)

`DONE`: **step 48,828 / 299,999,232 tokens / loss 4.55** (16h48m wall, ~4.75k tok/s average,
1.5 epochs of the 200M-token corpus, LR cosine to 6e-5). Final checkpoint sha256
`4b6168d9...` (813,419,375 B, verified), converted GGUF 308 MB with the SmolLM2 BPE tokenizer;
Python full-window forward vs llama.cpp KV-cached prefill **1.907e-05** (PASS).
Loss trend: 16.4M 5.39 / 90M 5.03 / 163.8M 4.54 / 238M 4.38 / 262M 4.36 / 299.9M 4.55.

## Run history

- 1st run (`tardits-train`): healthy to step 2600 / 15.97M tokens (loss 5.6), then the VM was
  **pruned** by Colab at 22:23:49 because the training cell had been orphaned by a 1800s exec.
  The last 15-min save was **step 1941 / 11.93M tokens**; everything after it is lost (<=15 min).
- 2nd run (`tardits-train2`, resumed 2026-11-12T22:40): fresh VM, same Drive run dir, attached
  execs of /content/tardits/run_remote.py with the same env; auto-resumes from `ckpt.pt`. Long runs
  must always be attached - an exec that returns early leaves the VM cullable.
- Observed: the attached exec can return after ~20 min (harness-injected interrupt); the supervisor
  immediately re-attaches and the script resumes from the last 15-min checkpoint, so nothing is
  lost beyond that window. Tokenization is now cached on the VM (400 MB, 200M tokens), so
  re-attaches skip the ~10 min prep.
- A full `ckpt.pt` (~813 MB) download can exceed the plugin transfer window while the VM is busy;
  retry it between blocks (an idle VM worked; so did a retry while training was attached).
- **Harness-interrupted attached execs do not kill a detached trainer.** The run that survived the
  night is `setsid`-detached (`/tmp/train.log`) with an attached monitor/heartbeat cell for VM
  liveness; client drops/kernel restarts lose nothing while the VM stays up. Dense checkpoints are
  the real protection: `CKPT_EVERY_S=300` (the 900s interval lost ~3.8M tokens per interrupted
  block). Overnight it reached **step 17,880 / 109.85M tokens / loss 4.87** at ~4.7k tok/s.

## Collected checkpoints (local, gitignored)

| file | step / tokens | parity | notes |
|---|---|---|---|
| `models/tardits/hyper_l2_smollm2_e1.pt` | 979 / 6.01M | 4.768e-06 | first words |
| `models/tardits/hyper_l2_smollm2_e1_step1941.pt` | 1941 / 11.9M | 7.629e-06 | fluent-ish English |
| `models/tardits/hyper_l2_smollm2_e1_110M.pt` | 17783 / 109.3M | 4.435e-05 | real English prose (loss 4.87) |
| `models/tardits/hyper_l2_smollm2_e1_146M.pt` | 23887 / 146.8M | 2.575e-05 | coherent English (loss 4.81) |
| `models/tardits/hyper_l2_smollm2_e1_final.pt` | 48828 / 300.0M | 1.907e-05 | **final**: grammatical English, loss 4.55 |

Sample (300M final, `-p "The most important thing" -n 70 --temp 0.8`):
`" about your life is to have a positive or negative impact on your health and wellbeing. This is
a way to take your own stress-free and healthy lifestyle. You can also help with your
health-related health and safety concerns. ..."`
and `-p "The future of artificial intelligence"`: `" is to be a key player in the future of science
as a leader in the field of technology. What are the main challenges in science and technology?
..."`
Honest note: samples oscillate; the 260-300M window is best, some greedy samples still loop
("a bit of a bit of a bit ..."). Converted GGUF: `models/tardits/hyper_l2_smollm2_final.gguf`.

Sample (146M tokens, `-p "The most important thing" -n 70 --temp 0.8`):
`" about our experience is that they are not only a great team. They are our team's team and we
are ready for the next 18 years. If you are looking for an experienced team, you will be able to
find a team who is dedicated to coaching. ..."`

Sample (110M tokens, `llama-completion -p "The most important thing" -n 60 --temp 0.8`):
`" about the internet is the fact that is why the software is going to be a good idea of how
the industry is being done, it is very important to know the need to improve the security and
its overall job as the tool is used to reduce the costs of the data. When you get to"`
and `-p "Once upon a time"`: `", you get to the point of your life, you get your time to get
the job done. To make a job, you need to have your own knowledge. ..."`

Sample (11.9M tokens, `llama-completion -p "The most important thing" -n 60 --temp 0.8`):
`" that I have been going to do more to change my health in my life. I read the things I can do
with you! My last month I have been having a new company on this day in your home to the day of
school. I love you, for a few minutes and I was"`

## Probe bug found by the trained checkpoint (2026-11-12)

The spread matrices are probed from the reference module; the probe originally left the module
bias in place, so every column carried the bias and the graph added it again. Random fixtures
initialise the bias to zero, so every earlier parity test was blind to it; the trained checkpoint
exposed it (max_abs 13.0). Fix: zero `lin.bias` while probing and add the bias once. The full
16-check suite still passes afterwards.
- Long runs need an attached client (monitor/heartbeat cell) for VM liveness, but the trainer
  itself should be `setsid`-detached so client interruptions do not stop it; checkpoint every
  300s means a reclaimed VM loses at most that window.

## Collect + verify

```bash
# download runs/<run>/ckpt.pt -> models/tardits/hyper_l2_smollm2_e1.pt
cd tardits2gguf && uv run python -m tardits2gguf.convert \
  --ckpt ../models/tardits/hyper_l2_smollm2_e1.pt \
  --tokenizer-dir ../build/tokenizers/smollm2 \
  -o ../models/tardits/hyper_l2_smollm2_e1.gguf
# numeric check: full-window forward in Python vs llama.cpp KV-cached prefill
uv run python tools/check_trained.py --ckpt ... --tokenizer-dir ... --gguf ...
# and listen:
../build/bin/llama-completion -m ../models/tardits/hyper_l2_smollm2_e1.gguf \
  -p "The quick brown fox" -n 40 --temp 0.8
```

## Gotchas

- `colab_drive_auth` is the one human click; it is idempotent and only needed once per VM.
- While a long `colab exec` is attached, `colab_ls` on a kernel path can time out (`cli_timeout`)
  - read Drive paths instead; the run dir is written continuously.
- The VM is idle-culled (~20 min) without an attached exec; training must run attached.
- Unauthenticated HF downloads can stall; keep `TOKENS` modest or cache the token file so a
  retry does not re-tokenize.
