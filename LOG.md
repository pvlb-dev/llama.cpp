# LOG - change history (newest last)

Format: date/title, **Changed**, **Verified**, **Rollback**. Detail lives in
[`AGENTS.d/state.md`](AGENTS.d/state.md); git history has the diffs.

## 2026-11-11T18:00Z - Project kickoff: fork bootstrap, map, devops files

- **Changed:**
  - `ml-lab/llama.cpp` turned into a real fork: fetched
    `ssh://git@git-dsh/mirrors/llama.cpp.git` (master `956591f`), reset the local `master`
    to it, replaced Master's placeholder commit `7e72663` on `origin` with
    `git push --force-with-lease=master:7e72663… origin master`.
  - repo-local identity `dsh <dsh@pvlb.dev>`, GPG signing (`gpg.format=openpgp`,
    `commit.gpgsign=true`, key `7639CA2B…B3D4733B`); `origin` ->
    `ssh://git@git-dsh/ml-lab/llama.cpp.git`, `upstream` ->
    `ssh://git@git-dsh/mirrors/llama.cpp.git`.
  - added `AGENTS.md` (map + trigger table), `TARDITS.md` (human pitch), `AGENTS.d/`
    (`state.md`, `upstream.md`, `gguf-bridge.md`, `tardits.md`, `runtime.md`, `build.md`,
    `android.md`, `cxx.md`, `workflow.md`, `git.md`, `research/`, `reference/`,
    `input/README.md`), `input -> AGENTS.d/input` symlink, `.gitignore` additions.
  - vendored upstream `AGENTS.md` to `AGENTS.d/reference/upstream-AGENTS.md` (our root map
    replaces it in-tree).
- **Verified:** `git ls-remote origin` -> `956591f4570aa6636895d90439892fef7c075b17`;
  `ssh -F ~/.ssh/dsh.config -T git@git-dsh` -> "Hi there, dsh!"; GPG secret key present;
  stock CPU build recipe verified (see `AGENTS.d/build.md`); `git status` clean before this
  commit.
- **Rollback:** `git push --force-with-lease=master:956591f… origin 7e72663` restores the
  placeholder; this commit is reverted with `git revert <sha>` (docs only, no system change).
- **Note:** the one-time placeholder replacement is the only force-push on `master`; from
  here on, `master` moves forward only (see `AGENTS.d/git.md`).

## 2026-11-11T18:30Z - Re-scope to hyper + RAT; Python env; converter and goldens

- **Changed:**
  - scope: the port targets **`hyper` + `rat`** (Master, 2026-11-11); `real` is demoted to an
    optional plumbing smoke test. Re-scoped `AGENTS.md`, `AGENTS.d/state.md`,
    `AGENTS.d/gguf-bridge.md`, `AGENTS.d/runtime.md`, `AGENTS.d/cxx.md`, `AGENTS.d/tardits.md`,
    `TARDITS.md`; new `AGENTS.d/lina.md` + `AGENTS.d/research/lina-notes.md` (RAT research tree
    digest, read-only).
  - `tardits2gguf/` added as a standalone uv project (Python 3.13): `tardits 0.3.0` from PyPI,
    `torch 2.15.0+cu132` (CPU runtime), `gguf 0.19.0` editable from `./gguf-py`; workspace-local
    `UV_CACHE_DIR`/`UV_PYTHON_INSTALL_DIR` (sandbox).
  - converter `tardits2gguf/src/tardits2gguf/convert.py` (split real/imag planes, flattened
    2-D tensors, lm_head row permutation, exact round-trip check); `goldens.py` for reference
    outputs.
- **Verified:**
  - PyPI tardits 0.3.0 strict-loads the LinA checkpoints (RAT 44.76M floats = 12L/512x64/b1024,
    hyper 11.26M floats = 9L/296x8) - no version skew.
  - `rat45m.gguf` 388 tensors / 177.7 MB and `hyper11m.gguf` 292 / 44.8 MB; converter round-trip
    compares bit-identical; `gguf_dump.py` shows 23 KV pairs; `llama-gguf ... r n` reads it;
    stock `llama-cli` fails with `unknown model architecture: 'tardits'` (correct until M2).
  - goldens: `tardits2gguf/goldens/{rat45m,hyper11m}.{npz,json}`; RAT greedy 8 =
    `[14, 0, 65, 78, 68, 0, 84, 72]`; scan-vs-step abs drift 5.07e-3 at T=44 (LinA #23 -> goldens
    are the `step` path).
- **Rollback:** revert this commit; `models/`, `.uv-cache/`, `.uv/`, `tardits2gguf/.venv/` are
  gitignored; checkpoints stay in the read-only LinA tree.

## 2026-11-11T19:05Z - M2a: `tardits` arch loads GGUF, first-token parity

- **Changed:**
  - C++: `LLM_ARCH_TARDITS` (+ name map, 3 tensor-name enums); `src/models/tardits.cpp` with
    hparams/tensors loader for split planes and a single-token, zero-state RAT graph; model
    factory and rope-type cases. `tardits2gguf/tools/tardits_parity.cpp` parity harness.
  - converter: standard llama.cpp hparams keys (`tardits.context_length`, `.embedding_length`,
    `.block_count`, `.attention.head_count[_kv]`, `.attention.layer_norm_rms_epsilon`); both
    GGUFs regenerated.
  - docs: `AGENTS.d/state.md`, `AGENTS.d/runtime.md`, `TARDITS.md`, `AGENTS.d/research/m2-notes.md`
    (recurrent-memory recipe for M2b).
- **Verified:** build clean (`cmake --build build --target llama`); GGUF loads through the new
  arch; `./build/tardits_parity models/tardits/rat45m.gguf 52 goldens/rat45m_t0.f32` ->
  `max_abs_diff=3.815e-06`, argmax 72 both sides; Python `step` golden dumped
  (`tardits2gguf/goldens/rat45m_t0.{bin,json}`).
- **Known gaps:** graph asserts `n_tokens == 1` (prefill/M2b), recurrent memory not wired,
  `test-llama-archs` has no case for the arch.
- **Rollback:** revert this commit (C++ files + docs); `models/` GGUFs are gitignored.

## 2026-11-11T19:15Z - M2b: recurrent state + fused scan op; RAT runs in llama.cpp

- **Changed:**
  - `llm_arch_is_recurrent()` -> true, `llama_arch_supports_save()` -> false,
    `tests/test-llama-archs.cpp` excludes the arch; state size derived from the SSM hparams
    fields (no `llama-hparams.*` patch).
  - new fused op `ggml_tardits_scan` (CPU f32) in `ggml/include/ggml.h`, `ggml/src/ggml.c`,
    `ggml/src/ggml-cpu/{ops.h,ops.cpp,ggml-cpu.c}`: `S = S (x) gamma + v (x) conj(k)`,
    `out = S (x) q` over the token block, returning out planes + new state.
  - `src/models/tardits.cpp`: batched projections/SAIL/norms over the ubatch, state read via
    `build_rs`, one scan op per layer, state written back with `ggml_cpy`.
  - `tardits2gguf/tools/tardits_prefill.cpp` (prefill + greedy parity), fixed the greedy chain
    in `goldens.py`, refreshed goldens.
- **Verified:**
  - token 52: `max_abs_diff=3.815e-06` (argmax 72 both);
  - 44-token prefill: `max_abs_diff=3.338e-06` for `n_ubatch=44` and `n_ubatch=16`;
  - greedy 8 `[0, 52, 72, 69, 0, 83, 84, 65]` identical to PyTorch across 8 separate
    `llama_decode` calls;
  - `llama-completion -m models/tardits/rat45m.gguf -p "The quick brown fox" -n 16` ->
    `"The quick brown fox is the same thi"`;
  - `llama-tokenize` round-trips the char vocab; `test-llama-archs` skips `tardits`.
- **Rollback:** revert this commit; `models/` GGUFs are gitignored.

## 2026-11-11T19:05Z - M3: HyperFormer runs in llama.cpp (`tardits-hyper`)

- **Changed:**
  - second arch string `tardits-hyper` (attention family) next to `tardits` (recurrent/RAT);
    the arch string is the memory-layout contract. Hybrid memory was tried first and rejected:
    `build_inp_mem_hybrid()` builds both sub-inputs, and a uniform file crashes in `set_input`
    on the unused half.
  - converter: hyper `out_proj` is folded into one real `2C x 2C` matrix (+ `2C` bias) applied by
    `build_attn`; standard GGUF hparams keys are prefixed per arch string; hyper GGUF reconverted.
  - `src/models/tardits.cpp`: per-family graph - RAT path unchanged, HyperFormer path adds GyRoPE
    (stock `ggml_cos`/`ggml_sin` + repeats), `{2hs,H,T}` attention via `build_attn` with
    `n_embd_head_k/v_full = 2*hs`, plane-major out split, SAIL/norm shared.
  - `tardits2gguf/tools/check_parity.sh` (four numeric checks) + README; goldens for hyper
    single-step added.
- **Verified:** `check_parity.sh` 4/4 PASS - rat single-step 3.815e-6, rat prefill-44 3.338e-6,
  hyper single-step 1.907e-6, hyper prefill-44 1.907e-6 (and `n_ubatch=16`); greedy-8 for hyper
  `[0, 52, 72, 69, 0, 83, 84, 79]` identical, RAT unchanged; both families generate via stock
  `llama-completion`; `test-llama-archs` skips both archs (151/151 passed).
- **Rollback:** revert this commit; `models/` GGUFs are gitignored.

## 2026-11-11T20:30Z - M4a: HyperFormer levels 2-4 (quaternion, octonion, sedenion)

- **Changed:**
  - new `ggml_cd_mul` op (CPU f32, levels 1-4) for the elementwise Cayley-Dickson product.
  - converter: level >= 2 path - single real tensors, probe-derived spread matrices for every
    hypercomplex linear, interleaved component layout, lm-head column permutation, GyRoPE
    theta/axis, `tardits-hyper` arch string (same as level 1).
  - graph: level >= 2 branch - custom token-id input (embeddings are n*C wide), `{n,C,T}`
    layout, GyRoPE rotor via ggml_cos/sin + cd_mul, attention over n*hs real channels with
    `wo=nullptr` then spread out_proj, generalised HyperRMSNorm; RAT still level 1 only.
  - fixtures/regression: `tools/make_random_fixtures.py` (deterministic random-init quat/oct/sed
    checkpoints), `check_parity.sh` extended to 10 checks.
- **Verified:** quat single-step 5.066e-07 / prefill 6.557e-07; oct 5.364e-07 / 4.768e-07;
  sed 3.278e-07 / 3.874e-07; all greedy chains exact; level-1 RAT/hyper regression unchanged;
  all five GGUFs generate via `llama-completion`. `check_parity.sh` 10/10 PASS.
- **Rollback:** revert this commit; `models/` GGUFs/checkpoints are gitignored.

## 2026-11-12T20:58Z - M4b: RAT levels 2-4 in llama.cpp

- **Changed:**
  - new `ggml_tardits_scan_cd` op: fused hypercomplex RAT step for a whole token block
    (`S_t = cd_mul(S,gamma) + cd_mul(v,conj(k))`, `out = scale*sum_k cd_mul(S,q)`), level in
    op params, gamma `[n,hs_v,hs_k,H]`, state `[n*hs*hs*H]`; the level-1 scan op is untouched.
  - graph: level >= 2 branch now serves both families (RAT: recurrent scan; HyperFormer:
    GyRoPE + attention); loader loads `attn_gamma` for RAT and rope params for hyper.
  - converter: level >= 2 conversion moved to `tardits2gguf/src/tardits2gguf/convert_hc.py`
    (shared layout for both families, gamma vs rope); main dispatch now routes every level >= 2
    checkpoint there (both arch strings).
  - fixtures/regression: random-init RAT level 2-4 fixtures + goldens; `check_parity.sh` now runs
    16 checks.
- **Verified:** ratquat 1.587e-06 / 1.311e-06, ratoct 8.345e-07 / 8.941e-07, ratsed
  5.513e-07 / 5.215e-07 (single-step / prefill-44), greedy chains exact; level-1 RAT/hyper
  regression unchanged (16/16 PASS); all three RAT CD GGUFs generate via `llama-completion`
  (random-init, so gibberish is expected).
- **Rollback:** revert this commit; `models/` GGUFs/checkpoints are gitignored.

## 2026-11-12T21:20Z - M4c: SmolLM2 BPE tokenizer in GGUF

- **Changed:** converter gained `--tokenizer-dir` / `--tokenizer-json`; writes a GPT-2-style BPE
  that stock llama.cpp loads (`model = gpt2`, `.pre = smollm`, tokens, merges, CONTROL token
  types, bos/eos/unk ids, add_bos/eos false). `smollm` pre-tokenizer required for SmolLM2's
  Digits+ByteLevel sequence (verified against 5 candidate pre types; gpt-2/qwen2/llama-bpe
  all fail some whitespace/detok cases). Char-level `--vocab` path unchanged.
  New `tardits2gguf/tools/check_tokenizer.py` + `tools/tardits_tokenizer.cpp` compare exact ids
  and detokenization against the HF `tokenizers` reference (95 cases, 10 categories).
- **Verified:** encode 95/95, detok 95/95, special probes 3/3; `rat45m.gguf` and
  `hyper11m.gguf` regenerate byte-identically (sha256); `check_parity.sh` 16/16 PASS.
- **Why:** the trained hypercomplex checkpoint uses the SmolLM2 tokenizer (real words instead of
  characters), so the GGUF must carry a real BPE tokenizer for `llama-completion` to speak.

## 2026-11-12T20:50Z - M4d: Colab training pipeline, quaternion run started

- **Changed:** `tardits2gguf/colab/{prepare_tokens,train_hyper,run_remote}.py` (FineWeb ->
  SmolLM2 tokens -> HyperFormer training with Drive checkpoints + periodic greedy samples),
  `tools/check_trained.py` + `tools/tardits_parity_ids.cpp` for trained-checkpoint parity,
  `AGENTS.d/colab.md` (Drive layout, env contract, collect/verify, gotchas).
- **Run:** `hyper-l2-smollm2-e1` on a T4 via dsh-colab: level 2, C=160 H=8 (hs=20), 6 layers,
  block 512, batch 12, lr 6e-4, 49.36M params, 200M-token corpus (FineWeb sample-10BT with the
  SmolLM2 49152 BPE tokenizer). ~7.0k tok/s fp32; loss 10.5 -> 8.2 in the first 0.5M tokens.
  Checkpoint every 15 min to `MyDrive/tardits/runs/hyper-l2-smollm2-e1/ckpt.pt`.
- **Next:** when a checkpoint is worth it, convert with `--tokenizer-dir build/tokenizers/smollm2`
  and compare C++ KV-cached prefill against the Python full-window forward (`check_trained.py`),
  then listen to `llama-completion`.

## 2026-11-12T21:16Z - M4e: trained quaternion checkpoint speaks through llama.cpp (+ probe bias fix)

- **Found by the first trained checkpoint:** `spread_hyperlinear` probed the reference
  `HyperLinear` with its bias still attached, so every spread column contained the bias vector
  and the graph added it a second time. Random fixtures init the bias to zero, so the whole
  level 2-4 parity suite was blind to it; the trained (non-zero-bias) checkpoint showed
  max_abs 13.0. Fix: zero `lin.bias` during probing, emit `hc_interleaved(b)` once.
  Probe-vs-module is now 5.7e-7 on trained block-0 weights; 16/16 parity still PASS.
- **Trained checkpoint end to end:** `hyper-l2-smollm2-e1` (level 2, 49.36M params, FineWeb +
  SmolLM2 BPE, step 979 / 6.01M tokens) converts with `--tokenizer-dir`; Python full-window
  forward vs llama.cpp KV-cached prefill **4.768e-06**; stock `llama-completion`:
  greedy `" of the U.S. and the U.S. and ..."`, temp 0.8 `" in the same issue the right and the
  end of the next four-year-old ... I have been a good thing for the past 20 years ..."`.
- **Run state:** step 2180, 13.4M tokens, loss 5.6, ~6.5k tok/s, still training to 300M.

## 2026-11-12T21:40Z - collected 11.9M-token checkpoint: more fluent

- Step 1941 / 11.9M tokens (loss ~5.5) converts with the same pipeline: Python vs llama.cpp
  **7.629e-06** parity (PASS), and the samples are noticeably more fluent:
  `"The most important thing that I have been going to do more to change my health in my life..."`
  and `"The quick brown fox are available in the field, and a new way to improve your brand ..."`.
- Local snapshots: `models/tardits/hyper_l2_smollm2_e1.pt` (6.01M) and
  `hyper_l2_smollm2_e1_step1941.pt` (11.9M), both gitignored; training continues to 300M.

## 2026-11-12T21:45Z - training run pruned, resumed from step 1941

- First run (`tardits-train`) was healthy to step 2600 / 15.97M tokens (loss 5.60) but Colab
  **pruned** the VM at 22:23:49 because the kernel cell was orphaned by a 1800s exec. Last saved
  checkpoint: step 1941 / 11.93M tokens (the <=15 min of training after it is lost).
- Resumed on a fresh T4 (`tardits-train2`, same Drive run dir) from step 1941 with one attached
  `timeout_s=28800` exec; the previous checkpoint (step 1941) is already collected locally and
  verified (7.629e-06 parity, samples in `AGENTS.d/colab.md`).
- Lesson recorded: long training cells must be attached; a returned exec leaves the VM cullable.

## 2026-11-13T04:05Z - overnight run reached 110M tokens: real English through llama.cpp

- Run survived the night after switching to a `setsid`-detached trainer + attached monitor cell and
  `CKPT_EVERY_S=300` (the 900s interval had been losing ~3.8M tokens per interrupted block).
- Drive: step 17,880 / **109.85M tokens** / loss **4.87** / ~4.7k tok/s (37% of the 300M budget).
- Collected `ckpt.pt` (813 MB) -> `models/tardits/hyper_l2_smollm2_e1_110M.pt`; converted with the
  SmolLM2 tokenizer -> `hyper_l2_smollm2_110M.gguf`; Python full-window forward vs llama.cpp
  KV-cached prefill **4.435e-05** (PASS, <1e-4).
- It speaks English now, e.g. `-p "The most important thing" --temp 0.8`:
  `" about the internet is the fact that is why the software is going to be a good idea of how the
  industry is being done, it is very important to know the need to improve the security ..."`
- Stopped the spare idle session `m2-base` to save compute units; training continues toward 300M.

## 2026-11-13T06:05Z - CD levels 1-7 (128D): "arbitrary dimensions" is real

- Relaxed the `level <= 4` sanity asserts in `ggml_cd_mul`, `ggml_tardits_scan_cd` and the
  arch hparams loader to level <= 7 (128 real component dims). Kernels are recursive, so this
  was the only structural cap.
- Converter: spread matrices are now analytic (`einsum("oiq,pqr->oipr")`, the module's own
  `w_mat`, verified 1.5e-6 on trained weights) instead of an O(n^2)-forward probe; the CD table
  is built vectorized from tardits' recursive product (level-7 table in 0.7 s). This also fixed
  a latent level>=3 bug: the earlier `_cd_mul_py` used complex multiplication inside the CD
  halves, which silently corrupted octonion tables (level 2 was unaffected).
- `make_random_fixtures.py --goldens` now regenerates level 2-7 fixtures AND goldens; the parity
  suite runs **20 checks, 20/20 PASS**. Level 7 (128D): hyper 1.132e-06 / 7.600e-07, rat
  5.960e-07 / 8.345e-07 (single-step / prefill-44), greedy chains exact.
- The Colab training run kept baking in the background (110M-token checkpoint already speaks).

## 2026-11-13T06:40Z - 146.8M-token snapshot: coherent English

- Block 2 finished; subagent pulled the step-23887 / 146.8M-token checkpoint (813 MB, reassembled
  from 7 split parts because the plugin transfer cap is 180s -> absolute-path + `split -b 120M`).
- Converted with the SmolLM2 tokenizer: Python full-window forward vs llama.cpp KV-cached prefill
  **2.575e-05** (PASS). Samples are now coherent, grammatical English:
  `"The most important thing about our experience is that they are not only a great team. They are
  our team's team and we are ready for the next 18 years. ..."`
- Loss 4.81, 147.6M tokens, ~4.7k tok/s (thermal down from 5.45k); ETA to 300M ~10:35. Training
  continues `setsid`-detached with an attached monitor; a heartbeat client keeps the VM alive
  between blocks.

## 2026-11-13T15:10Z - FINAL: 300M-token quaternion model done and speaking

- Run `hyper-l2-smollm2-e1` finished: **step 48,828 / 299,999,232 tokens / loss 4.55** after
  16h48m on the T4 (4.75k tok/s avg; 1.5 epochs of the 200M-token FineWeb corpus; final LR 6e-5).
- Final checkpoint (813,419,375 B, sha256 `4b6168d9...`) downloaded via the split-120M + reassemble
  recipe, converted with the SmolLM2 BPE tokenizer -> `models/tardits/hyper_l2_smollm2_final.gguf`
  (308 MB). Python full-window forward vs llama.cpp KV-cached prefill **1.907e-05** (PASS).
- Speaks grammatical English, e.g. `-p "The most important thing" --temp 0.8`: " about your life is
  to have a positive or negative impact on your health and wellbeing..."; `-p "The future of
  artificial intelligence"`: " is to be a key player in the future of science as a leader in the
  field of technology...". Honest: quality oscillates, best window 260-300M, some samples loop.
- Ops lessons recorded: one agent per VM (two attached clients queue each other); heartbeats must
  yield the kernel for checkpoint collection; 180s transfer cap -> split the ckpt.
- Colab session stopped after collection.

## 2026-11-18T18:10Z - WereRAT/Tessa runs in llama.cpp (`tesseract` arch)

- New arch `tesseract` for the hijack student: level-1 complex RAT trunk (768, 9L, 48 heads,
  block 2048) + frozen SmolLM2-135M `E` (49152x576) and tied head, with a real bridge pair
  (`in_proj` 576->1536 biased, `out_proj` 1536->576 unbiased); `loss.target=post_norm` so no
  teacher out_norm. Trunk tensors keep the TARDITS plane layout, memory is recurrent.
- Converter `tardits2gguf/convert_wereat.py` (teacher E upcast to f32, bridge kept explicit,
  SmolLM2 BPE tokenizer) -> 402 MB f32 GGUF; new `tardits2gguf/tools/check_wereat.py`
  rebuilds the PyTorch reference without importing hijack and runs the C++ parity harness.
- Verified: **4/4 parity PASS** on prompts of 4-49 tokens (max_abs 1.9e-5 .. 2.6e-5, identical
  argmax); scan-vs-step drift documented up to 1.9e-2 at T=49 (recurrence golden, LinA #23).
  Tokenizer round trip OK; generation coherent; CPU 458 MB RSS, ~31 tok/s generation, load 135 ms.
- Patch surface: `LLM_ARCH_TESSERACT` + two bridge tensors + explicit string-key `get_key`
  instantiations in llama-model-loader.cpp. Limits: f32/no quant, n_seqs=1, CUDA scan fallback.

## 2026-11-18T18:45Z - public-readiness: AGENTS.d split, README hero, quantization

- Workflow migration: `devops/` moved verbatim to the private repo `agentic/llama.cpp`
  (forge), cloned into the project tree as `AGENTS.d/` and gitignored here. The map
  `AGENTS.md` stays and links into `AGENTS.d/`; `input` now symlinks `AGENTS.d/input`;
  tracked references updated. The project repo can go public without the workflow/private
  notes (pattern matches the already-migrated `hijack`, `whaledroid`, `wink` repos).
- README: new fork header (hero `docs/assets/art/rat-at-llama.jpg`, what the fork adds,
  status, upstream README below the divider).
- Quantization: `src/llama-quant.cpp` gate now accepts the `.weight.real/.imag` split
  planes and keeps `attn_gamma` F32 (the scan kernel reads it as raw floats). WereRAT
  step-31500: F32 402 MB -> F16 203 MB / Q8_0 109 MB / Q5_1 87 MB / Q4_0 73 MB; argmax
  unchanged for all, F16 greedy identical for 40 tokens, Q4_0 after ~3. Gamma precision
  sim: F16/8-bit keep argmax, 4-bit gamma flips one. Docs `AGENTS.d/quantization.md`.
- Direction docs: `AGENTS.d/upstream-pr.md` (CPU-only staged PR stack) and
  `AGENTS.d/mobile-tesseract.md` (Tesseract Android app first, WhaleDroid second);
  issues #9 (quant matrix), #10 (mobile app), #11 (upstream stack).

## 2026-12-08T13:06Z - SFT v2 checkpoint + bridge-aware quantization

- New SFT envelope (`tessa-step101500-sft150-infer.pt`, WebDAV `tesseract/weights/Tessa/`):
  `config`, `teacher_tensors.embedding` (trained E, fp32), `base`; trunk/bridge state dict
  unchanged. Converter + `check_wereat.py` now accept base AND SFT formats; E from the
  checkpoint when present.
- Converted `tessa-sft150.gguf` (402 MB): parity **4/4 PASS** (1.9e-5..2.3e-5, argmax
  identical). Samples still leak special tokens (LEGATO, `<file_sep>`, EOS) as the SFT README
  warns; engine handles them fine.
- LinA photonic findings transferred to weights: the real output bridge is the fragile boundary.
  Q4_0 default flipped an argmax on the SFT checkpoint; keeping both bridge matrices F16 fixes
  it (3/3, 74 MB) and costs ~1 MB. `src/llama-quant.cpp` now forces bridge_in/bridge_out F16
  whenever quantizing; gamma stays F32.
- SFT quants: Q4_0 76 MB / Q8_0 111 MB / F16 203 MB, argmax 3/3 each.
- Android M1: arm64 cross-build started with NDK r28c (build-android).

## 2026-12-08T14:35Z - Android engine + installable CPU APK, app repo bootstrapped

- `android/tesseract` (new app repo) set up: README/project description, AGENTS.md table,
  private knowledge repo `agentic/tesseract-android` (cloned as AGENTS.d/), `input` drop box,
  four GGUF candidates in `input/weights/` (base/SFT x Q4_0/Q8_0) and `scripts/manifest.json`
  with real sha256/size, plus `scripts/package-android.sh`.
- Engine cross-built for android arm64-v8a (`build-android/`, libs + llama-cli), packaged with
  the fork pin. Installable CPU APK built from the fork's `examples/llama.android`
  (JDK 17 toolchain, NDK r28c, build-tools 37.0.0, CMake 3.22; debug APK 120 MB) and stored in
  `build/android-dist/tesseract-android-arm64-debug.apk`.
- CI: manifest validation + Authorized-Integration OIDC package publish workflow scaffolded in
  the app repo (AUDIENCE variable). The forge runner has no Android SDK/NDK, so the APK build
  stays on t14; package publish needs a dist bundle (operator/CI follow-up).

## 2026-12-08T15:15Z - upstream sync trial (793 commits) + tests

- Fetched upstream/master `5e070c036` (b12336, 2026-12-08): 793 commits since the 2026-11-11
  fork point (984 since v0.9.0). `llama-cli --version` reports 1.1.1-dev.
- Trial merge on branch `sync/upstream-2026-12` (pushed): 6 mechanical conflict files
  (AGENTS.md ours; ggml op enum/names/count; llama-arch arch+tensor tables; models.h structs),
  one API break fixed (`build_attn` signature lost an argument, both tardits call sites).
- Verification on merged tree: tardits parity 20/20, WereRAT SFT 4/4 (1.9e-5..2.0e-5),
  test-llama-archs 162/162, llama-completion and llama-quantize (bridge F16 policy) work.
- Upstream now documents its add-model requirements (conversion/ + gguf-py + tools) and has a
  stricter AGENTS.md contribution guide; PR plan updated in AGENTS.d/upstream-pr.md.
- Not merged to master yet: the app is pinned to `dc570530e`; merging implies bumping the app
  engine pin and rebuilding the APK.

## 2026-12-08T16:20Z - merge upstream sync into master

- `master` fast-forward-merged the tested `sync/upstream-2026-12` line: merge commit
  `7b975cff7` (upstream head `5e070c036`, b12336). Fork is now current with upstream again.
- Post-merge verification on master: tardits parity **20/20**, WereRAT SFT **4/4**,
  `test-llama-archs` **162/162**, `llama-completion` + `llama-quantize` (bridge F16 policy)
  work; `llama-cli --version` reports 1.1.1-dev.
- App repo (`android/tesseract`) engine pin bumped `dc570530e` -> `7b975cff7`; Android engine +
  APK rebuilt from the merged tree via `scripts/package-android.sh`.
- PR strategy unchanged in shape but now needs `conversion/` + gguf-py integration first
  (upstream `HOWTO-add-model.md`); PR branches / a separate repo under the forks org will be
  decided once the app ships.

## 2026-12-08T19:20Z - ChatML template + Android adapter fixes (issue #12)

- **Changed:** `examples/llama.android/lib/src/main/cpp/ai_chat.cpp` now prefers the GGUF's
  `tokenizer.chat_template` (the Tesseract `other`/`self` format) and falls back to the generic
  `"chatml"` template only when the file has none. Added ChatML/EOG stop-token ids,
  `appendMessageNative()` for history replay, `cancelGeneration()` in the Kotlin wrapper,
  model-derived context (2048), and fixed the `processUserPrompt` stop-position/truncation
  accounting.
- **Converter:** regression test in `tardits2gguf/tests/test_convert_wereat.py` covers the
  embedded template.
- **Verified:** converter test 1/1 passes. `llama-cli --chat-template chatml` on the SFT Q4_0
  formats the prompt and generates (host: 97 t/s prefill, 58 t/s generation). On the Android
  side the same file loads on rosemary (276-653 ms) and generates at ~44 tok/s with the model's
  embedded template; the UI streams and stops at `<|im_end|>`.
- **Rollback:** `git revert <commit>`; existing GGUFs stay usable because the JNI fallback is
  independent of the converter change.

## 2026-12-08T19:35Z - GitHub Actions removed; tesseract chat template embedded in GGUF

- Removed `.github/workflows/`, `.github/actions/` and `.github/labeler.yml`; kept the issue/PR
  templates. This repo is mirrored to GitHub read-only, not built there; the upstream workflow
  set caused GitHub Actions notifications for a CI that does not exist for this fork.
- `convert_wereat.py` now writes `tokenizer.chat_template` for the trained tesseract format:
  object-oriented ChatML (`other`/`self`, no system prompt, generation prompt
  `<|im_start|>self\n`); role names are ordinary text tokens, `<|im_start|>`/`<|im_end|>` are
  special (ids 1/2).
- Regenerated base + SFT GGUFs and the Q4_0/Q8_0 quants with the template; verified via
  `llama-server /apply-template` (byte-identical to the tesseract renderer) and
  `/v1/chat/completions`. Server needs `-np 1` (single-sequence RAT; documented).
- `ml-lab/tesseract` now documents the format in `docs/chat-format.md` (linked from README);
  the app repo's weights + manifest were refreshed with the new hashes/sizes.
