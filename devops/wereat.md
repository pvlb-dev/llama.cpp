# WereRAT / Tesseract (`tesseract` arch)

The `ml-lab/hijack` student model: a plain TARDITS **level-1 RAT trunk** (768 complex,
9 layers, 48 heads, block 2048) with the **frozen SmolLM2-135M token embedding `E`**
(49152 x 576) and its tied head bolted on, plus a real bridge pair between the teacher's
real space and the complex latent. This is the model family behind the "Tessa" chat target.

## Math / flow

```
tokens -> E [49152,576] -> in_proj (576 -> 1536, bias) -> real_to_complex
       -> RAT trunk (9 x complex 768, gamma, SAIL, HyperRMSNorm)
       -> ln_f -> complex_to_real -> out_proj (1536 -> 576, no bias)
       -> tied head: logits = z @ E^T        (no teacher out_norm: loss.target = post_norm)
```

- Bridge: `hijack/adapters.py:RealBridges`; reference loader `hijack.niah.load_wereat_checkpoint`.
- `head_norm` = (`loss.target == "pre_norm"`); the step-31500 checkpoint is `post_norm`, so the
  teacher `out_norm` is not needed and `tardits.head_norm=false` in the GGUF.
- Teacher embedding is upcast to f32 in the GGUF (lossless wrt the f16 source); the checkpoint
  itself carries only `hijack_config` + teacher metadata, not `E`.

## GGUF layout (arch string `tesseract`, recurrent memory)

| tensor | shape (ggml ne) | meaning |
|---|---|---|
| `token_embd.weight` | `{576, 49152}` | teacher `E`, also reused for the tied head |
| `bridge_in.weight` / `.bias` | `{576, 1536}` / `{1536}` | teacher -> latent (`in_proj`) |
| `bridge_out.weight` | `{1536, 576}` | latent -> teacher, columns permuted to plane-major input |
| `blk.i.attn_{q,k,v,output}.{weight,bias}.{real,imag}` | `{768,768}` / `{768}` | complex trunk linears |
| `blk.i.ffn_{gate,up,down}.*` | same | SAIL linears |
| `blk.i.attn_gamma.weight.{real,imag}` | `{256, 48}` | per-(v,k) complex decay |
| `blk.i.attn_norm/ffn_norm.weight`, `output_norm.weight` | `{768}` | HyperRMSNorm weights (eps 1e-6 semantics) |

Standard hparam keys are prefixed `tesseract.*`; the `tardits.*` custom keys are reused for the
trunk (`tardits.arch=rat`, `level=1`) plus `tardits.bridge=real`, `tardits.teacher_d=576`,
`tardits.head_norm=false`. Tokenizer: SmolLM2 BPE (`tokenizer.ggml.pre=smollm`).

## Convert + check

```bash
cd tardits2gguf
export UV_CACHE_DIR=$PWD/../.uv-cache HF_HOME=$PWD/../.hf-cache HF_HUB_OFFLINE=1
uv run --with transformers python -m tardits2gguf.convert_wereat \
  --ckpt ../models/wereat/tessa-step31500-infer.pt \
  --tokenizer-dir ../build/tokenizers/smollm2 \
  -o ../models/wereat/tessa-step31500.gguf
uv run --with transformers python tools/check_wereat.py     # reference vs llama.cpp
```

`check_wereat.py` rebuilds the reference without importing `hijack` (tardits RAT + bridges),
produces **step-recurrence** goldens and compares them with `tardits_parity_ids`.

## Verified (step-31500 inference checkpoint, 2026-11-18)

- **Parity 4/4 PASS**: max_abs 2.384e-05 / 1.907e-05 / 1.907e-05 / 2.575e-05 for prompts of
  4-49 tokens; argmax identical. Goldens = step recurrence, i.e. the same math as the C++ scan.
- Scan-vs-step drift on the same prompts: 3.7e-4 ... **1.9e-2** at T=49 (the known de Moivre
  drift, LinA #23) - another reason the runtime uses the exact recurrence.
- Tokenizer round trip works (`llama-tokenize` on the `tesseract` GGUF).
- Generation smoke test is coherent English; e.g. `-p "Tessa says:" -n 60 --temp 0.8`:
  `"I want to get more work than I can to go out and do it. We are going to take some time for
  our projects to do something to get rid of the issues that make us work..."` (the demo JSON
  was sampled by the PyTorch generator with different sampler settings, so compare qualitatively).
- CPU (t14, no GPU visible): load 135 ms (mmap, 402 MB f32 GGUF), max RSS **458 MB**,
  prompt eval ~98 tok/s on a short prompt, generation **~31 tok/s** (default threads).
  `ggml_tardits_scan`/`ggml_cd_mul` currently have no CUDA kernels, so a CUDA build would still
  run the trunk scan on CPU; bridge matmuls and the tied head are standard ops.

## Limits / next

- Quantization: f32 first (402 MB); f16/q8 later, same policy as tardits (tesseract #4).
- `n_seqs = 1` (recurrent state) and no chunked-prefill carry test beyond 49 tokens yet.
- This is the mid-training base (step 31.5k, ~130M tokens), not the SFT'd Tessa.
- Upstream patch surface grew by `LLM_ARCH_TESSERACT`, two bridge tensors and explicit
  string-key `get_key` template instantiations in `src/llama-model-loader.cpp`.
