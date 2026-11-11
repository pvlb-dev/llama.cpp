# TARDITS - the model source of truth (port view)

What we are porting, and which invariants must survive. The port targets **`hyper` and
`rat`**; `real` is the tutorial baseline and not a goal. Research checkpoints/configs live in
the LinA tree ([`lina.md`](lina.md)). The canonical docs stay in `ml-lab/tardits`
([`AGENTS.md`](https://git.pvlb.dev/ml-lab/tardits) and `docs/model-internals.md`); this page
is the port-focused digest. Exact tensor names and the
op inventory: [`research/tardits-inventory.md`](research/tardits-inventory.md).
GGUF mapping: [`gguf-bridge.md`](gguf-bridge.md). C++ side: [`runtime.md`](runtime.md).

**Never modify the tardits checkout** `~/Projects/tardits` (read-only for this project); it is
another project's working tree. Bits we need are read from it or copied into `devops/research/`.

## The families

| `arch` | class | attention | levels | shipped config |
|---|---|---|---|---|
| `real` | `RealGPT` | causal softmax + NeoX RoPE + SwiGLU + KV cache | 0 | `real.yaml` (not a port target) |
| `hyper` | `HyperFormer` | real part of Hermitian `QK†`, softmax; no KV cache | 1-4 | `complex`, `quaternion`, `octonion`, `sedenion` |
| `rat` | `RAT` | linear fast-weight memory, learned hypercomplex decay; O(1) decode | 1-4 | `rat`, `inter` |

`model.arch` selects the class (`real|hyper|rat`, aliases `gpt`, `realgpt`, `hyperformer`,
`lina`); `model.level` selects the algebra. The checkpoint stores `ModelConfig` but **not** the
arch and **not** the tokenizer - the YAML/vocab must travel with it.

Level: `level 0` = real, `1` = complex C, `2` = quaternion H, `3` = octonion O (alternative),
`4` = sedenion S (non-alternative, zero divisors). `hd = 2^(level-1)` complex components,
`n = 2^level` real dims. Hypercomplex tensors are `torch.complex64` with a trailing `hyper_dim`
axis `hd`.

## Shipped configs (from `examples/configs/`)

| config | arch | level | block | heads | n_embd | layers | head_size |
|---|---|---:|---:|---:|---:|---:|---:|
| `real` | real | 0 | 64 | 8 | 96 | 4 | 12 |
| `complex` | hyper | 1 | 128 | 6 | 84 | 8 | 14 |
| `quaternion` | hyper | 2 | 64 | 4 | 24 | 4 | 6 |
| `octonion` | hyper | 3 | 64 | 4 | 8 | 3 | 2 |
| `sedenion` | hyper | 4 | 32 | 2 | 4 | 2 | 2 |
| `rat` | rat | 1 | 128 | 6 | 84 | 8 | 14 |
| `inter` | rat | 1 | 128 | 4 | 64 | 4 | 16 |

`sedenion.yaml` is HyperFormer level 4, not RAT. Params are 12k - 842k, so the whole matrix is
convertible and testable on CPU; v1 parity scope is `real`, `complex`, `rat`, `inter` (level 0-1,
all stock ggml ops), with levels 2-4 "runs, slower" until the `cd_mul` kernel lands.

## Per-family forward, in one paragraph each

**RealGPT.** `tok_embd -> [block: x = x + ln(sa(x)); x = x + ln(ffwd(x))] -> ln_f -> lm_head`.
Default `norm: branch` normalizes the **sublayer output** before the residual; `norm: pre` is
the canonical `x + sublayer(ln(x))`. Attention: fused `c_attn` (no bias), split q/k/v, NeoX
RoPE on q/k, causal softmax, `proj` (bias). RoPE base 10000, pairs `(i, i+hs/2)`, even
`head_size`. RMSNorm eps = `finfo(f32).eps = 1.1920929e-7`. SwiGLU hidden = `int(C*8/3)`,
bias-free. LM head has a bias and is untied. KV cache holds post-RoPE k and v.

**HyperFormer.** `HyperEmbedding -> [block: x = x + ln(sa(x)); x = x + ln(sail(x))] -> ln_f ->
real lm_head`. Four `HyperLinear` projections; q/k get GyRoPE; scores are `Re(q . conj(k))`
(= a plain real dot product on split real/imag vectors) scaled by `1/sqrt(real head dim)`;
softmax weights are real, values stay hypercomplex; SAIL = `w3(cd_mul(w1(x), w2(x)))` (the
nonlinearity is the hypercomplex product). No KV cache in Python - the C++ port adds one.
`HyperRMSNorm` normalizes amplitudes, not components.

**RAT.** `q,k,v = HyperLinear(x)`; ingestion `kv = v ⊗ conj(k)`; recurrence
`S_t = cd_mul(S_{t-1}, gamma) + kv_t`; recall `out = sum_k cd_mul(S_t, q) * scale` then
`out_proj`. `gamma` is a full `hs x hs` rotor per head, capped at save time - never
renormalize, never assume `|gamma| = 1`. No RoPE, no KV cache; state is fixed size
`[H, hs, hs, hd]` complex per layer.

## Invariants that must survive the port

1. **RAT `forward == step`** - C++ prefill and decode must use the same recurrence (do not
   reimplement the de Moivre scan; the inventory explains why the recurrence is the semantic
   reference and avoids f32 overflow/chunk heuristics).
2. **No scan at level >= 4** - the algebra is non-alternative; only the exact sequential
   recurrence is valid.
3. **`gamma` is stored as trained** - do not renormalize, and do not assume `|gamma| <= 1`.
   The `gamma_max` cap runs trainer-side after each optimizer step, not at save time, so
   pre-cap checkpoints can exceed 1 (13.5k pre-`#23` 44M: `1.0010`; 33M 22k s1337: `1.00099`).
   The M1 pick (`rat2/rat_l1_45m_22k.pt`) is audited at `0.99951`. `|gamma| < 1` is the memory
   horizon; above 1 grows the state. Audit, never clamp.
4. **RAT order matters** - `v ⊗ conj(k)` (value left), recall `(S ⊗ q)` summed over the key
   axis, `scale = 1/sqrt(n*hs)`; non-commutative at level >= 2.
5. **Three complex orderings exist in the code** - canonically `r0,i0,r1,i1,...`; a wrong
   interleave silently permutes quaternion axes (GyRoPE tests pin it). Derive the CD
   multiplication table from the recursion, never hand-write octonion signs.
6. **RAT has no positional offsets** - `Rattention.step(x, state, pos)` ignores `pos`, there is
   no RoPE, no position table; the only order is the recurrence. That is deliberate: the
   learned complex decay carries both the forgetting horizon and the relative phase, so it
   acts as a position encoding for free (it was an accidental re-derivation of GyRoPE -
   removing the explicit position embedding made the loss better). Parity scope is
   `T <= block_size` (1024 = `n_ctx_train`).
6. **HyperRMSNorm is not RMSNorm** - `rms = rsqrt(2*mean(real^2) + 1e-6)`, see
   [`runtime.md`](runtime.md) for the stock-kernel equivalent.
7. **RealGPT RoPE is NeoX-style** - if mapping onto a stock arch, permute q/k at conversion;
   our own arch can call the NEOX rope mode directly.
8. **`block_size` is the training window, not a hard cap** - beyond it both models
   extrapolate; only speed claims are fair there.
9. **Parity goldens come from the `step` recurrence, not the training scan** - the level-1
   de Moivre scan drifts (measured 7.83e-3 abs logit diff at T=16 on the 44M RAT; LinA #23).
   `forward`/`prefill` are the scan; `step` is the reference.
10. **RAT2 is on hold** (operator decision 2026-10-30, negative result) - do not port
    `experiments/rat2/` or `dagorat`/bidirectional; the target is shipped RAT v1.

## Checkpoints

`torch.save({"model_state_dict": ..., "config": ModelConfig})`, loaded with
`weights_only=False` (pickle; trusted local files only), strict `load_state_dict`. Buffers:
`blocks.i.sa.tril` (real/hyper) and `blocks.i.sa.rope.t` (hyper) - **RAT has none**. Level 1
uses `..._proj.linear.weight`, level >= 2 uses `..._proj.weight` - branch on level. Very old
checkpoints may reference `tardits.modules.conf.ModelConfig` (module deleted) and not unpickle;
all modern ones use `tardits.models.base.ModelConfig` (shim recipe in
[`research/lina-notes.md`](research/lina-notes.md)).

## Differences from the research repo (do not "fix" them here)

- The Python repo uses a de Moivre parallel scan for training; the C++ runtime should not.
- Python HyperFormer/GPT generation recomputes windows (O(T^2)); the C++ port caches.
- TARDITS `bidirectional` (denoiser) mode is not shipped and does not generate; out of scope
  until asked.
- Quantization is not in the Python reference at all; treat any quant result as new evidence.
