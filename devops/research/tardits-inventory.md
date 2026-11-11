# TARDITS internals inventory for GGUF/C++ port

Read-only recon of `/home/pvl/Projects/tardits` (pyproject 0.3.0, torch 2.13, Python 3.13).
Nothing was written or modified there. This file is a memory of the source; the source is
canonical. Method: static derivation from the code (`models/{base,registry,real,hyper,rat}.py`,
`modules/{core,base,trainer}.py`, `train.py`, `gen.py`, `examples/configs/*.yaml`), cross
checked against `AGENTS.md`, `docs/model-internals.md`, `docs/repo-map.md`, and the tests.
Shapes were computed from the constructors + shipped YAMLs.

Caveat: the tardits checkout has **no `.venv`**, torch is not installed on this box, and
`examples/saved/` is empty (gitignored). No runtime state_dict/logit dump was possible. Re-run
section 13 step 1 in a `uv sync` env before trusting the exact shapes.

## 1. What the library is

Three families, one config, char-level tokenizer, CPU-first. `model.arch` selects the class,
`model.level` the algebra. Levels: 0 real, 1 complex, 2 quaternion, 3 octonion (alternative),
4 sedenion (non-alternative, zero divisors); `hd = 2^(level-1)` complex components, `n = 2^level`
real dims.

| arch | class | attention | notes |
|---|---|---|---|
| `real` | `RealGPT` (`models/real.py`) | causal softmax + learned RoPE, SwiGLU | `level` 0, KV cache, chunked prefill |
| `hyper` | `HyperFormer` (`models/hyper.py`) | softmax on real part of Hermitian QK, GyRoPE | no KV cache; generation is O(T^2) |
| `rat` | `RAT` (`models/rat.py`) | linear fast-weight memory, O(1) decode | learned hypercomplex decay `gamma`, recurrent state |

Entry points: `train.py` (`ttrain`), `gen.py` (`tgen`); registry aliases `gpt|realgpt -> real`,
`hyperformer -> hyper`, `lina -> rat`.

| config | arch | level | block | n_head | n_embd | n_layer | head_size |
|---|---|---:|---:|---:|---:|---:|---:|
| `real.yaml` | real | 0 | 64 | 8 | 96 | 4 | 12 |
| `complex.yaml` | hyper | 1 | 128 | 6 | 84 | 8 | 14 |
| `quaternion.yaml` | hyper | 2 | 64 | 4 | 24 | 4 | 6 |
| `octonion.yaml` | hyper | 3 | 64 | 4 | 8 | 3 | 2 |
| `sedenion.yaml` | hyper | 4 | 32 | 2 | 4 | 2 | 2 |
| `rat.yaml` | rat | 1 | 128 | 6 | 84 | 8 | 14 |
| `inter.yaml` | rat | 1 | 128 | 4 | 64 | 4 | 16 |

`sedenion.yaml` is `hyper` (HyperFormer), not `rat`. No shipped config uses `rat` at level >= 4,
but `-a rat` with `level: 4` is accepted.

## 2. Config and checkpoint format

`ModelConfig` (`models/base.py`): `level=1, block_size=8, vocab_size=74, n_head=4, n_embd=32,
n_layer=3, dropout=0.2, norm="branch", bidirectional=False`. `__post_init__` requires `level>=0`,
positive dims, `n_embd % n_head == 0`, `norm in {branch,pre}`. `arch` is not a field: the CLIs
`pop("arch")` before building it (a new selector must be popped too).

`TrainerConfig` (`modules/trainer.py`): batch_size, max_iters, seed, eval_interval,
learning_rate, weight_decay, `gamma_max=1.0` (RAT only), eval_iters, checkpoint, save_interval.
`MLFlowConfig`: logging only. `data:` has `input_path` (default `examples/data/shakespeare.txt`),
optional memmapped `train_bin`/`val_bin` + `dtype`, `vocab_save_path`.

Checkpoint = `torch.save({"model_state_dict": ...; "config": ModelConfig}, path)`, loaded with
`torch.load(weights_only=False)` (config is a pickled dataclass), then strict `load_state_dict`.
Consequences: the checkpoint does **not** record arch (need YAML or `-a`; mandatory because
level-1 hyper and rat share key names), does not contain the tokenizer, and old checkpoints that
reference `tardits.modules.conf.ModelConfig` will not unpickle. `weights_only=False` executes
pickle: only convert trusted local files.

## 3. Tokenizer and vocabulary

Char level, built at train time and not stored in the checkpoint.

- `train.py`: `chars = sorted(list(set(text)))`, writes `"".join(chars)` to `vocab_save_path`
  (raw UTF-8, no trailing newline; if `\n` is in the charset the file starts with a newline).
- `vocab_size = len(chars)`; `stoi = {ch:i}`, `itos = {i:ch}`.
- Shakespeare corpus (1,115,394 bytes) gives **vocab_size = 65**, charset
  `"\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"`, sorted ASCII order:
  id 0 = newline, 1 = space, 2 = `!`, ..., 39 = `A`, ..., 64 = `z`. ASCII only, no BOM/CR.
- **No BOS/EOS/UNK/PAD.** Unseen chars raise `KeyError` (generation from a prompt with an
  unseen char crashes). Sampling defaults `temp=1.0`, `top_k=10`; no repetition penalty, no stop
  token, length-bounded. `_sample_next` masks logits in place below the k-th value then softmaxes.

## 4. Algebra layer: exact semantics and layout

All hypercomplex tensors are `torch.complex64` (two f32 per component) with a trailing
`hyper_dim` axis of `hd` complex components.

### 4.1 Canonical real ordering (three exist in the code - pick one and document it)

| order | used by | definition |
|---|---|---|
| **interleaved** `(re_0,im_0,re_1,im_1,...)` | complex64 memory, `cd_mul` table, HyperLinear spread, GyRoPE packing | real dim `2k` = comp[k].real, `2k+1` = comp[k].imag |
| per-channel block `[re_0..re_{hd-1}, im_0..im_{hd-1}]` | `HyperLMHead` flatten | channel-major, real block then imag block |
| torch `.real` view flatten of `[C,hd]` | converter views | component-fast, `r = c*hd + k` |

Recommended: split `.real`/`.imag` tensors on disk, interleaved order as the canonical
in-memory vector layout (it is complex64 memory order; `t.view(torch.float32)` yields `[...,2]`).

`cd_conjugate(x, level)`: level 1 `conj(x)`; level >= 2 `cat([cd_conjugate(x1), -x2], -1)` on
the two halves of the last axis.

`cd_mul(a, b, level)` (standard Cayley-Dickson, `a` left): level 1 `a*b`; level >= 2
`(a1,a2)*(b1,b2) = (a1*b1 - conj(b2)*a2, b2*a1 + a2*conj(b1))`. Cost `n^2 = 4^level` real
multiplies per hypercomplex multiply (lvl1 4, lvl2 16, lvl3 64, lvl4 256).

`_cd_multiplication_table(level)` (lru cache, **not** in state_dict): dense `T[n,n,n]` with
`c_r = sum_{p,q} T[p,q,r] a_p b_q`, built by running `cd_mul` on one-hot basis vectors. In C++
generate the table from the same recursion (or hardcode levels 1-4) - do not hand-write
octonion/sedenion sign rules.

### 4.2 Shared layers (`modules/core.py`)

**HyperLinear(in, out, level, bias=True)**
- level 1: submodule `self.linear = nn.Linear(in,out,bias,dtype=complex64)`;
  forward `linear(x.squeeze(-1)).unsqueeze(-1)`. Keys `linear.weight` `[out,in]`,
  `linear.bias` `[out]`, complex64.
- level >= 2: `weight` `[out,in,hd]`, `bias` `[out,hd]`, complex64. Forward: spread the weight
  to a real matrix and use one real GEMM:
  `wr = stack([w.real,w.imag],-1).flatten(-2)` `[out,in,n]`;
  `G = einsum("oiq,pqr->oipr", wr, T)`; `w_mat = G.permute(0,3,1,2).reshape(out*n, in*n)`;
  `xr = stack([x.real,x.imag],-1).flatten(-2).flatten(-2)` `[...,in*n]`;
  `yr = F.linear(xr, w_mat)`; view `[...,out,n]`; `complex(yr[...,0::2], yr[...,1::2])`; + bias.
  The spread matrix is derived every forward in Python, never stored.

**HyperRMSNorm(dim, level, eps=1e-6)**: weight `[dim,1]` broadcast over hd.
`ampsq = (re^2+im^2).sum(-1)` over components, `ampsq /= hd`,
`rms = rsqrt(ampsq.mean(-1, keepdim=True) + eps)`, `out = x*rms*weight`.
Identity: `rms = rsqrt(2*mean_all_real_squares + eps)` where the mean is over the `2*C*hd` real
values of the token (see gotcha 11.3).

**HyperDropout(p)**: complex-safe dropout, one shared real mask; no-op in eval. `nn.Dropout`
raises on complex CPU tensors.

**SAIL(dim, level)**: `w1: dim->dim`, `w2: dim->dim`, `w3: dim->dim` (HyperLinear each; 7
projections per block = 4 attention + 3 SAIL). `forward = w3(cd_mul(w1(x), w2(x)))`. No
activation - the CD product is the nonlinearity. RealGPT has `block.ffwd` (SwiGLU) instead.

**HyperEmbedding(vocab, C, level)**: weight `[V,C,hd]` complex64, forward is `weight[idx]` ->
`[B,T,C,hd]`.

**HyperLMHead(C, V, level)**: one **real** `nn.Linear(C*n -> V, bias=False)`, key
`lm_head.lin.weight` `[V,C*n]`. Forward `cat([x.real,x.imag],-1)` `[B,T,C,2hd]` ->
`flatten(-2)` `[B,T,C*2hd]` -> linear. Equivalent to two real GEMMs on split re/im vectors
(10.3); no bias.

**GyRoPE(head_size, block_size, n_head, level)**: learnable hypercomplex RoPE, HyperFormer only
(commented out in RAT). Params `theta` `[H,hs]` f32, `axis_params` `[H,hs,n-1]` f32; persistent
buffer `t` `[block_size]` (regenerated; drop). With `u = axis_params/||axis_params||` over the
last axis (recomputed each forward but constant at inference), `phi = theta * position`:
`rotor_real = cat([cos phi, sin phi * u], -1)` `[1,H,T,hs,n]`, packed
`rotor = complex(rotor_real[...,0::2], rotor_real[...,1::2])`, then `cd_mul(x, rotor)`.
Component 0 of the rotor = `cos phi + i sin phi u_0`; component k >= 1 = `sin phi u_{2k-1} +
i sin phi u_{2k}`; t=0 is identity. Level 1 = complex rotation by `+/-phi` (`u = +/-1`).
Level <= 3: unit rotor, normal-preserving. Level 4: unit sedenion rotors do **not** preserve
norm in general - do not assume `|y| = |x|`.

## 5. RealGPT forward graph (level 0)

`x = token_embedding_table(idx)` `[B,T,C]`; per block (default `norm="branch"`):
`x = x + ln1(sa(x))`; `x = x + ln2(ffwd(x))`; then `ln_f`, `lm_head`. `norm="pre"` gives the
canonical `x + sa(ln1(x))`.

Attention (`CasualSelfAttention`): `c_attn = nn.Linear(C, 3C, bias=False)`, q/k/v = contiguous
C chunks, view `[B,nh,T,hs]`, RoPE on q and k with `start_pos`, optional KV cache (post-RoPE k,
v; append along sequence), `wei = q @ k^T / sqrt(hs)`, causal mask `k_pos <= q_pos`, softmax,
dropout, `out = wei @ v`, `proj` (bias, dropout).
RoPE is **NeoX style**: `inv_freq = 1/10000^(2i/hs)`, `i < hs/2`; `emb = cat(freqs,freqs,-1)`;
`rotate_half(x) = cat(-x[hs/2:], x[:hs/2])`, i.e. pairs `(i, i+hs/2)`, base 10000. `head_size`
must be even. cos/sin caches are non-persistent buffers, not in state_dict.
`SwiGLU`: `hidden = int(C*8/3)` (truncated; C=96->256, 84->224, 24->64, 8->21, 4->10),
`gate = silu(w(x))`, `out = out_proj(gate * v(x))`, all bias-free, dropout after out_proj.
Norms are `nn.RMSNorm(C)`, weight `[C]`, **eps defaults to `finfo(f32).eps = 1.1920929e-7`**,
not 1e-5. `lm_head = nn.Linear(C,V)` **with bias**, untied from the embedding.
Generation: `LMCoreMixin.generate` (O(T^2) crop) or `prefill` + `generate_cached` (O(T), cache
grows lazily past `block_size`).

## 6. HyperFormer forward graph (levels 1-4)

`x = HyperEmbedding(idx)` `[B,T,C,hd]`; per block `x = x + ln1(sa(x))`, `x = x + ln2(sail(x))`;
then `ln_f`, `lm_head`.

`HyperSelfAttention` (four HyperLinear C->C projections `q/k/v/out_proj`):
q,k,v -> `[B,nh,T,hs,hd]`; `q,k = rope(q,k)`; flatten last two axes to `[B,nh,T,hs*hd]`
complex; `wei = (q_flat @ k_flat.adjoint()) / sqrt(hs*n)`, take `.real`;
`masked_fill(tril[:T,:T]==0, -inf)`; softmax over keys; dropout;
`out_flat = wei.to(complex64) @ v_flat`; reshape to `[B,T,C,hd]`; `out_proj`.
Key identity: `Re(q . conj(k))` = plain real dot product of the split (real,imag) flattened
vectors, and `1/sqrt(hs*n)` = `1/sqrt(real head dim)`. So scores/mask/softmax/weighted sum are
**stock real attention ops** on `2*hs*hd` real channels per head; only GyRoPE and the complex
projections are special. `tril` `[block_size,block_size]` is a persistent buffer (in
state_dict) - drop it. No KV cache: generation recomputes a cropped window; a C++ port should
add a k/v cache (complex split per head).

## 7. RAT forward graph (levels 1-4)

`Rattention` (module attr `block.sa` for checkpoint compatibility):
- `q,k,v = HyperLinear(C->C)(x)`, view `[B,nh,T,hs,hd]`. No RoPE, no q/k norm.
- Ingestion `kv_outer = cd_mul(v.unsqueeze(-2), cd_conjugate(k).unsqueeze(-3))` ->
  `[B,nh,T,hs_v,hs_k,hd]`, i.e. `v_i (x) conj(k_j)` per head pair.
- State per layer/batch: `[B,nh,hs,hs,hd]` complex64, zeros at sequence start.
  Recurrence `S_t = S_{t-1} (x) gamma + kv_t` (gamma on the right).
- `gamma` `[1,H,1,hs,hs,hd]` complex64, initialised on the unit sphere per hypercomplex entry
  (`||gamma||_2 = 1` over hd components). It is a full `hs x hs` rotor per head. Training caps
  `|gamma| <= gamma_max` after each step (`Trainer._cap_gamma`); checkpoints are already capped -
  do not renormalize at load, and do not assume `|gamma| = 1`.
- `_decay_add(state, kv) = cd_mul(state, gamma.squeeze(2)) + kv`.
- Scan (levels 1-3, training/prefill): `gpow, ginv = _compute_gamma_powers(T)`;
  `X = cd_mul(kv_outer, ginv)`; `S = cd_mul(cumsum(X, dim=T), gpow)`. de Moivre decomposition:
  `r = ||gamma||`, `theta = acos(Re(gamma_0)/r)`, unit imaginary direction `u` from
  `[i*Im(gamma_0), gamma_1..]`; `gamma^t = r^t (cos(t theta) + u sin(t theta))`, inverse with
  `1/r`. Valid levels 1-3 only (level 2/3 need associativity/alternativity; Artin holds for
  powers of one element).
- Levels >= 4: exact sequential recurrence, no scan. Do not extend de Moivre to level 4.
- Recall `out = cd_mul(S, q.unsqueeze(-3)).sum(-2) * scale`, `scale = 1/sqrt(n*hs)`, then
  `out_proj` + `HyperDropout` (only dropout in the model).
- Chunking: `_scan_chunk_size()` = `max(8, min(block_size,128, 25/log10(1/||gamma||_min)))`;
  `RAT.prefill` uses `_prefill_chunk_size()` similarly (`max(1,...)`). Purpose: keep `(1/r)^t`
  inside f32. `step(x, state, pos)` (T=1) is the O(1) inference path; `forward == step` is a
  hard invariant (`tests/test_rat_equivalence.py`), with a known level-1 exception when trained
  `|gamma| < 1e-8` within a 128-token window (#23).
- `RAT.prefill` (chunked scan, logits + states), `generate`, `generate_stream`, `init_states`;
  all reject `bidirectional`. Bidirectional (not shipped): full-window only,
  `S = scan(A) + scan(flip(A)).flip - A`, no state/generation.
- `RATBlock` = `sa` + `sail` + `ln1`,`ln2` (branch norm). Top level: embedding, blocks, `ln_f`,
  real `lm_head`.

## 8. Exact state_dict inventory

Symbols: `C=n_embd`, `H=n_head`, `hs=C/H`, `L=n_layer`, `hd=2^(level-1)`, `n=2^level`,
`V=vocab_size` (65 shipped), `hidden=int(8*C/3)` (RealGPT). `L` blocks in every arch;
RealGPT `blocks` is `nn.Sequential`, the others `nn.ModuleList`; key prefix `blocks.i.` in all.

RealGPT:

| key | shape | dtype |
|---|---|---|
| `token_embedding_table.weight` | `[V,C]` | f32 |
| `blocks.i.sa.c_attn.weight` | `[3C,C]` | f32 |
| `blocks.i.sa.tril` | `[block_size,block_size]` | f32 (buffer, drop) |
| `blocks.i.sa.proj.weight` / `.bias` | `[C,C]` / `[C]` | f32 |
| `blocks.i.ffwd.w.weight`, `.v.weight` | `[hidden,C]` each | f32 |
| `blocks.i.ffwd.out_proj.weight` | `[C,hidden]` | f32 |
| `blocks.i.ln1.weight`, `.ln2.weight`, `ln_f.weight` | `[C]` | f32 |
| `lm_head.weight` / `lm_head.bias` | `[V,C]` / `[V]` | f32 |

HyperFormer (level 1 vs level >= 2 key names differ - branch on `level`):

| key | level 1 | level >= 2 | dtype |
|---|---|---|---|
| `token_embedding.weight` | `[V,C,1]` | `[V,C,hd]` | complex64 |
| `blocks.i.sa.{q,k,v,out}_proj.linear.weight` | `[C,C]` | - | complex64 |
| `blocks.i.sa.{q,k,v,out}_proj.linear.bias` | `[C]` | - | complex64 |
| `blocks.i.sa.{q,k,v,out}_proj.weight` | - | `[C,C,hd]` | complex64 |
| `blocks.i.sa.{q,k,v,out}_proj.bias` | - | `[C,hd]` | complex64 |
| `blocks.i.sa.rope.theta` / `.axis_params` | `[H,hs]` / `[H,hs,1]` | `[H,hs]` / `[H,hs,n-1]` | f32 |
| `blocks.i.sa.rope.t` | `[block_size]` | same | f32 (buffer, drop) |
| `blocks.i.sa.tril` | `[block_size,block_size]` | same | f32 (buffer, drop) |
| `blocks.i.sail.{w1,w2,w3}.linear.weight` | `[C,C]` | - | complex64 |
| `blocks.i.sail.{w1,w2,w3}.linear.bias` | `[C]` | - | complex64 |
| `blocks.i.sail.{w1,w2,w3}.weight` | - | `[C,C,hd]` | complex64 |
| `blocks.i.sail.{w1,w2,w3}.bias` | - | `[C,hd]` | complex64 |
| `blocks.i.ln1.weight`, `ln2.weight`, `ln_f.weight` | `[C,1]` | same | f32 |
| `lm_head.lin.weight` | `[V,C*2]` | `[V,C*n]` | f32 |

RAT: same as above minus `rope.*` and `tril`, plus `blocks.i.sa.gamma`
`[1,H,1,hs,hs,hd]` complex64. RAT has no buffers at all.

Per-config counts (computed; "complex64 t." = complex64 entries; params = f32 scalars, buffers
excluded; GGUF F32 size = params*4):

| config | class | tensors | complex64 t. | params | incl. buffers | GGUF F32 |
|---|---|---:|---:|---:|---:|---:|
| real | RealGPT | 40 | 0 | 456,161 | 472,545 | 1.8 MB |
| complex | HyperFormer | 163 | 113 | 824,292 | 956,388 | 3.3 MB |
| quaternion | HyperFormer | 83 | 57 | 80,280 | 96,920 | 0.32 MB |
| octonion | HyperFormer | 63 | 43 | 20,664 | 33,144 | 0.13 MB |
| sedenion | HyperFormer | 43 | 29 | 12,948 | 15,060 | 0.06 MB |
| rat | RAT | 139 | 121 | 841,764 | 841,764 | 3.4 MB |
| inter | RAT | 71 | 61 | 258,368 | 258,368 | 1.0 MB |

Concrete shapes (representative):
`complex`: `token_embedding.weight [65,84,1]`, `q_proj.linear.weight [84,84]`, `.bias [84]`,
`rope.theta [6,14]`, `rope.axis_params [6,14,1]`, `rope.t [128]`, `tril [128,128]`,
`ln1.weight [84,1]`, `lm_head.lin.weight [65,168]`.
`quaternion`: `[65,24,2]`, `q_proj.weight [24,24,2]`, `.bias [24,2]`, `axis_params [4,6,3]`,
`lm_head.lin.weight [65,96]`, `ln* [24,1]`.
`sedenion`: `[65,4,8]`, `q_proj.weight [4,4,8]`, `.bias [4,8]`, `axis_params [2,2,15]`,
`tril [32,32]`, `lm_head.lin.weight [65,64]`.
`rat`: `q_proj.linear.weight [84,84]`, `gamma [1,6,1,14,14,1]`, `lm_head.lin.weight [65,168]`,
no buffers.
`real`: `c_attn.weight [288,96]`, `ffwd.w.weight [256,96]`, `ffwd.out_proj.weight [96,256]`,
`lm_head.weight [65,96]`, `lm_head.bias [65]`, `tril [64,64]`.
Not in state_dict: `_cd_table`, RoPE cos/sin caches (non-persistent), RNG generators.

## 9. Op inventory and mapping to stock llama.cpp / ggml

Verified in the mirrored tree (commit 956591f45): `GGML_OP_CUMSUM`, `GGML_OP_OUT_PROD`,
`GGML_OP_CONCAT`, `GGML_OP_ROPE`, `GGML_OP_SSM_SCAN`, `GGML_OP_RWKV_WKV7` exist;
`GGML_MAX_DIMS = 4`; **no complex type** (`GGML_TYPE_C64` absent). Tokenizer model string
`"rwkv"` -> `LLAMA_VOCAB_TYPE_RWKV` (greedy tokenizer, special ids default to NULL);
`tokenizer.ggml.tokens`/`token_type`/`scores` keys exist.

| TARDITS op | where | stock ggml? | notes |
|---|---|---|---|
| HyperLinear lvl1 (complex GEMM) | all 4 projections, SAIL, RAT, HyperFormer | **yes** | 4 real `MUL_MAT`: `yr=Wr xr - Wi xi`, `yi=Wi xr + Wr xi`; bias add |
| HyperLinear lvl>=2 | same | **yes** | precompute real spread matrix `[out*n,in*n]` -> one `MUL_MAT` (n times the bytes, see 10.1), or a `cd_mul_mat` kernel |
| cd_mul elementwise | SAIL interference, RAT kv_outer/decay/recall, GyRoPE rotor | **no** | new `ggml_cd_mul` (level param). Stock expansion: lvl2 ~16 MUL + 8 ADD/element, lvl4 ~256 MUL - impractical |
| cd_conjugate | RAT conj(k), GyRoPE | yes/cheap | lvl1 = negate imag; lvl>=2 = recursive component sign flips (fold into weights/constants or tiny op) |
| GyRoPE | HyperFormer | **no** (lvl>=2), yes lvl1 | normalize `axis_params` once at load; precompute `cos/sin(theta*t)` and `u`; then `cd_mul(x, rotor)`. lvl1 rotor = `cos +/- i sin` -> 4 MUL + 2 ADD |
| HyperRMSNorm | hyper/rat | **yes** with care | see 11.3: flatten token reals, `ggml_rms_norm` with eps 5e-7 and expanded weight `weight[c]/sqrt(2)` |
| HyperEmbedding | hyper/rat | **yes** | `GET_ROWS` on split `.real`/`.imag` rows |
| HyperLMHead | hyper/rat | **yes** | 2 real `MUL_MAT` (real-part W, imag-part W) + `ADD`, no bias |
| HyperSelfAttention scores | hyper | **yes** | real `MUL_MAT` on split Q,K; `SOFT_MAX`; 2 `MUL_MAT` with V real/imag |
| RealGPT attention + RoPE | real | **yes** | `ROPE` (NeoX, base 10000, pairs i/i+hs/2), `MUL_MAT`, mask, `SOFT_MAX`, `MUL_MAT`, KV cache |
| RealGPT SwiGLU | real | **yes** | `SILU(gate) * up`, down proj |
| branch norm | all | **yes** (graph shape) | `x = x + rms_norm(sublayer(x))`; not the llama pre-norm block |
| RAT lvl1 decay/ingest/recall | rat | **yes** | recurrence only: `OUT_PROD`/`MUL`/`ADD`; recall = batched `MUL_MAT` `[hs_v,hs_k] x [hs_k]` (batch B*nh) |
| RAT lvl>=2 | rat | **no** | same ops but hypercomplex -> `ggml_cd_mul`, or one fused `rat_step` |
| RAT de Moivre scan | rat prefill | not needed | use the recurrence for prefill in C++: T <= block_size = 128, avoids f32 overflow and chunk replication |
| gamma powers (if scan used) | rat prefill | host precompute | `r^t`, `cos(t theta)`, `sin(t theta)`, tiny (T*H*hs^2) |
| char tokenizer | all | **yes, likely** | `tokenizer.ggml.model="rwkv"` + 65 single-char tokens: greedy tokenizer gives one token per char, no BOS/EOS. Smoke-test, see 12.6 |

Smallest kernel surface: **one new elementwise `ggml_cd_mul`** (all levels) + precomputed spread
matrices for level >= 2 linears + host precompute for GyRoPE rotors. Everything else in the
shipped configs is stock ggml. Fused `cd_mul_mat`, `gyrope`, `rat_step` are optimizations.

## 10. Proposed GGUF representation

### 10.1 Storage options

| option | bytes vs complex | tensors | stock-op friendliness | verdict |
|---|---|---|---|---|
| **A. split `.real`/`.imag` per tensor** | 1x | 2x | best: every complex op becomes a small real graph; quantizes/reads like normal weights; no GGUF changes | **recommended** |
| B. one interleaved `[...,2hd]` tensor per complex tensor | 1x | 1x | opaque to stock ops; quant blocks mix re/im; only custom kernels consume it | optional derived form |
| C. pre-spread real matrices `[out*n,in*n]` on disk | n x (lvl1 2x, lvl2 4x, lvl3 8x, lvl4 16x) | 1x | fastest: one stock `MUL_MAT` per complex linear, no new kernel | optional mode; loader-side expansion preferred |
| D. new `GGML_TYPE_C64` | 1x | 1x | patch gguf+ggml+every backend+tooling and all readers | reject |

A is canonical. Expand to C in memory at load when it pays off: level <= 2, or the tiny shipped
configs where it is negligible (lvl2 C=24 -> `[96,96]` per projection; lvl4 C=4 -> `[64,64]`).
For a large level >= 3 model use a `cd_mul_mat` kernel instead.

Canonical ordering: split tensors store the torch tensor's real/imag parts with ggml
`ne0 = torch last axis`, i.e. torch `[out,in,hd]` complex -> GGUF `[hd,in,out]`; level 1
`[out,in]` complex -> two `[in,out]` real tensors. Hypercomplex elementwise ops and GyRoPE use
the **interleaved** real vector: from split tensors, `reshape(re,[1,N])`, `reshape(im,[1,N])`,
`concat(dim=0)` -> `[2,N]` whose flat memory is `r0,i0,r1,i1,...`, then view/reshape. The LM
head needs no interleaving: `logits = W_re @ x_re + W_im @ x_im`.

### 10.2 Metadata

One architecture is enough; family/level select the graph branch (families share embedding,
norm and head code). All keys need the arch prefix for `LLM_KV`.

```
general.architecture    = "tardits"
general.name            = "tardits-<arch>-l<level>-<C>x<L>"
tardits.arch            = "real" | "hyper" | "rat"
tardits.level           = int
tardits.block_size      = int    # training window / n_ctx train; crop for real+hyper
tardits.n_embd          = int
tardits.n_head          = int
tardits.n_layer         = int
tardits.vocab_size      = int    # must equal len(tokenizer.ggml.tokens)
tardits.hyper_dim       = int    # 2^(level-1), 1 for real (validation)
tardits.n_real_dims     = int    # 2^level, 1 for real (validation)
tardits.norm            = "branch" | "pre"   # real only; default branch
tardits.bidirectional   = bool   # rat only; default false
tardits.gyrope          = bool   # hyper only; true
tardits.dropout         = float  # training-only, informational
tardits.storage         = "split-re-im"
tokenizer.ggml.model    = "rwkv"
tokenizer.ggml.tokens   = [65 single-char strings, sorted-ASCII order]
tokenizer.ggml.token_type = [NORMAL x 65]
```

No EOS: runners must stop on length, not on a token. `n_ctx_train = block_size`.

### 10.3 Proposed tensor names

Names follow llama.cpp (`blk.%d.*`, `ne0` = row/input axis); `.real`/`.imag` are literal name
parts (llama.cpp matches exact strings). RealGPT (plain f32):

| checkpoint key | GGUF name | ggml shape |
|---|---|---|
| `token_embedding_table.weight` | `token_embd.weight` | `[C,V]` |
| `blocks.i.sa.c_attn.weight` | `blk.i.attn_qkv.weight` | `[C,3C]` |
| `blocks.i.sa.proj.weight/.bias` | `blk.i.attn_output.weight/.bias` | `[C,C]`, `[C]` |
| `blocks.i.ffwd.w.weight` / `.v.weight` / `.out_proj.weight` | `blk.i.ffn_gate.weight` / `ffn_up.weight` / `ffn_down.weight` | `[C,hidden]`, `[C,hidden]`, `[hidden,C]` |
| `blocks.i.ln1.weight` / `ln2.weight` / `ln_f.weight` | `blk.i.attn_norm.weight` / `ffn_norm.weight` / `output_norm.weight` | `[C]` |
| `lm_head.weight/.bias` | `output.weight/.bias` | `[C,V]`, `[V]` |

HyperFormer / RAT (split complex; `hd`, `n` from level):

| checkpoint key | GGUF names | ggml shape (each) |
|---|---|---|
| `token_embedding.weight [V,C,hd]` | `token_embd.weight.real` / `.imag` | `[C*hd, V]`, row order `r = c*hd + k` |
| `blocks.i.sa.{q,k,v,out}_proj.linear.{weight,bias}` (lvl1) | `blk.i.attn_{q,k,v}.{weight,bias}.real/.imag`, `blk.i.attn_output.*` | `[C,C]`/`[C]` |
| `blocks.i.sa.*_proj.{weight,bias}` `[out,in,hd]`/`[out,hd]` (lvl>=2) | same names | `[hd,in,out]` / `[hd,out]` (ne0=hd) |
| `blocks.i.sail.{w1,w2,w3}.*` | `blk.i.ffn_gate/ffn_up/ffn_down.*.real/.imag` | same rules as projections |
| `blocks.i.sa.rope.theta` | `blk.i.rope_theta` | `[hs,H]` (document axis order) |
| `blocks.i.sa.rope.axis_params [H,hs,n-1]` | `blk.i.rope_axis` | `[n-1,hs,H]`; store **normalized** `u` |
| `blocks.i.sa.gamma [1,H,1,hs,hs,hd]` | `blk.i.attn_gamma.real/.imag` | `[hd,hs,hs,H]` (4D) |
| `blocks.i.ln1.weight` / `ln2.weight` / `ln_f.weight` `[C,1]` | `blk.i.attn_norm.weight` / `ffn_norm.weight` / `output_norm.weight` | `[C]` |
| `lm_head.lin.weight [V,C*n]` | `output.weight.real` / `.imag` | `[C*hd,V]` each (split per channel) |
| `blocks.i.sa.tril`, `blocks.i.sa.rope.t` | **not written** | regenerate in code |

## 11. Numerical gotchas (ranked by likelihood of silent divergence)

1. **Three complex orderings** (4.1). A wrong interleave permutes quaternion axes - the repo
   fixed exactly that in GyRoPE (`tests/test_gyrope.py` pins it). Derive the spread table from
   recursive `cd_mul`; unit-test random hypercomplex multiplies against torch for levels 1-4.
2. **f32 everywhere**, including complex64 components and the CD multiply. Match f32; do not
   compute in f64 and compare exactly. Expect ~1e-5 relative logit agreement, not bit equality
   (PyTorch complex GEMM ordering differs).
3. **HyperRMSNorm is not plain RMSNorm**: it divides `ampsq` by `hd` before averaging, so
   `rms = rsqrt(2*mean_all_real_squares + 1e-6)`. Stock equivalent: `rms_norm(x_flat,
   weight_expanded/sqrt(2), eps=5e-7)` where the row is all `2*C*hd` token reals and
   `weight_expanded` repeats `weight[c]` for each of channel c's `2*hd` reals. A naive
   eps=1e-5 unexpanded-weight norm is wrong (sqrt(2) factor, wrong dim).
4. **`nn.RMSNorm` eps** (RealGPT) is `finfo(f32).eps = 1.1920929e-7`, not 1e-5. Set explicitly.
5. **Branch norm**: all families compute `x + norm(sublayer(x))`, not `x + sublayer(norm(x))`.
   RealGPT may be `pre` (metadata); do not reuse the stock llama block unchanged.
6. **RAT scan overflow/associativity**: `gamma_inv_t` uses `(1/r)^t`; with trained `|gamma| < 1`
   it grows and the Python code shrinks chunks (down to 8) to stay under ~1e25 in f32. Use the
   **recurrence** for C++ prefill/decode: it is the semantic reference, has no overflow, and
   avoids replicating chunk-size heuristics/boundaries. Never scan at level >= 4.
7. **Known reference bug**: level 1 with trained `|gamma| < 1e-8`, `forward` (scan) != `step`
   within 128 tokens (#23). Golden tests compare against `step`/recurrence, or skip that regime.
8. **`gamma` is a full `hs x hs` rotor** per head (`[1,H,1,hs,hs,hd]`), applied per state entry
   via `cd_mul(state, gamma.squeeze(2))`. Already capped at save time - do not renormalize; do
   not assume `|gamma| = 1` (checkpoints can have `|gamma| < 1`).
9. **`gamma` scan parameterization** (`theta = acos(Re(gamma_0)/r)`, unit imaginary direction
   from `[i*Im(gamma_0), gamma_1...]`) is level 1-3 only; copy verbatim if implementing the scan.
10. **GyRoPE**: normalizing `axis_params` once at load is identical to the per-forward
    normalization (parameters are constant at inference). Rotor is identity at t=0. Level 1
    rotor = `e^{i*u*phi}` (`u = +/-1`); level 4 rotors do not preserve norm.
11. **Level-1 key prefix**: state_dict has `...linear.weight` at level 1, `...weight` at level
    >= 2, and different bias shapes. Branch on `level` in the converter.
12. **Dropout**: all variants are no-ops in `eval()`. No dropout in the C++ graph. RAT applies
    `HyperDropout` after `out_proj` only.
13. **LM head**: no bias (hyper/rat) and real; RealGPT `lm_head` **has** bias. Embeddings are
    untied in all families.
14. **RealGPT RoPE is NeoX-style** (pairs `i, i+hs/2`, duplicated half frequencies, base 10000),
    `head_size` even. Not the llama "norm" rope mode.
15. **SwiGLU hidden = `int(C*8/3)`** (truncated), not a multiple of 256 and not `2.67*C`.
16. **RAT ordering**: `v (x) conj(k)` (value left, conjugated key right), recall `(S (x) q)`
    summed over the key axis, `scale = 1/sqrt(n*hs)`; same real head-dim scale in HyperFormer
    attention. Non-commutative: order matters.
17. **`cd_conjugate` at level >= 2 negates the second half** of the last axis after recursing -
    not `conj` of every component.
18. **KV cache**: RealGPT caches post-RoPE k and v; HyperFormer has none (add one in C++); RAT
    carries the fast-weight state `[B,nh,hs,hs,hd]` per layer (zeros at start, reset per
    sequence) and no k/v cache.
19. **Vocab ids are sorted-ASCII ranks, not ASCII**: id 0 = `\n`, 1 = space, ... The vocab must
    travel with the model (GGUF tokens array); never infer it from the charset.
20. **`block_size` is the training window**, not a hard cap. RealGPT prefill can exceed it (cache
    growth), RAT is unbounded, HyperFormer `tril` caps trained T and generation crops to it.
    `n_ctx_train = block_size`; beyond it is extrapolation.

## 12. Risks / decisions for the Lead

1. **No torch env on this box** (top blocker): `tardits/.venv` absent, no system torch, no
   checkpoints in `examples/saved/`. Converting or generating golden logits needs
   `uv sync --locked` in the tardits checkout (network, torch 2.13 wheel) or an operator-provided
   venv. Cheap workaround that needs no training: instantiate each config with
   `torch.manual_seed(...)`, dump state_dict + logits for fixed token ids, convert that.
2. **Dispatch**: one GGUF arch `"tardits"` with `tardits.arch` metadata (recommended: one
   loader/graph, family switch) vs three arch enum values.
3. **Storage**: split `.real`/`.imag` canonical + loader-side spread expansion (recommended v1)
   vs pre-spread on disk vs a complex type (reject). Decide whether the converter writes
   expanded matrices for level <= 2.
4. **Kernel scope**: minimum = one `ggml_cd_mul`; decide whether fused `cd_mul_mat`/`gyrope`/
   `rat_step` land now or after the reference port works.
5. **RAT prefill strategy**: recurrence (recommended) vs replicating the de Moivre scan +
   chunking for closer `forward` parity.
6. **Tokenizer**: `tokenizer.ggml.model="rwkv"` + 65 single-char tokens looks like the stock
   path (greedy, special ids NULL); smoke-test `llm_tokenize` -> `llm_token_to_piece` round trip
   for `\n`, space and a Shakespeare snippet. If it misbehaves, keep the tokens array for tooling
   and implement char<->id natively in the tardits loader and CLI prompt path. No EOS: runner
   must stop on length; check common sampler expectations on a vocab without special tokens.
7. **Android**: shipped configs are 0.06-3.4 MB / 12k-841k params, so a char-level demo is
   feasible. RAT (O(1) decode + persistent state) is the interesting target but needs the scouted
   tree's recurrent-state APIs (mamba/rwkv style). Suggest `rat` lvl1 84x8 or a smaller retrain.
8. **`sedenion.yaml` is HyperFormer level 4** - a full-config parity matrix needs level-4 GyRoPE
   and 256-MUL elementwise products, the worst case for stock-op expansion. Consider scoping v1
   parity to `real`, `complex`, `rat`, `inter` (all stock ops), with levels 2-4 "runs, slower"
   until `cd_mul` lands.
9. **Upstream**: llama.cpp AGENTS.md forbids autonomous-agent upstream PRs; keep this in the
   private fork unless the operator drives an upstream discussion.

## 13. Verification plan (needs a torch env)

1. Dump state_dict keys/shapes/dtypes for all 7 configs with random weights; diff against
   section 8.1 (section 8 tables are static - this is the ground-truth check).
2. Golden logits: fixed token ids -> `model.eval()` single forward, per config; save as text/npy.
3. Converter round trip: `.pt + config YAML + vocab` -> GGUF -> read back tensor dict; compare
   names/shapes/values against the split state_dict.
4. C++ numeric parity on GGUF vs golden logits (rtol ~1e-4 level 1, looser lvl 2-4).
5. Kernel unit tests: `cd_mul`, `cd_conjugate`, spread matrix, GyRoPE rotor, HyperRMSNorm, RAT
   one-token step vs torch, levels 1-4.
6. RAT equivalence: prefill-by-recurrence vs token-by-token `step` vs Python `step` (not scan).
7. Tokenizer: encode/decode all 65 chars plus a Shakespeare snippet.
