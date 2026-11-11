# M2b - recurrent-memory wiring for the `tardits` arch (RAT level 1)

Read-only study of the fork tree as it is now (2026 snapshot; `src/llama-memory-recurrent.*`,
`src/llama-graph.*`, `src/llama-hparams.*`, `src/llama-model.cpp`, `src/models/{delta-net-base,
mamba-base,rwkv7-base,qwen3next}.cpp`). The Lead's M2a skeleton (`LLM_ARCH_TARDITS`,
`src/models/tardits.cpp`, one-token graph, zero state) is already in the worktree and this note
is written to extend it, not replace it. Line numbers are this tree, not an older upstream.

## 1. How recurrent state is sized and allocated

| symbol | meaning | where |
|---|---|---|
| `hparams.n_embd_s()` | elements of **one sequence's s-state for one layer** (a scalar sized `n_embd_s`), **not** multiplied by `n_layer` | `src/llama-hparams.cpp:236-258` |
| `hparams.n_embd_r()` | same for the rolling state `r` (conv history / token shift / PLE) | `src/llama-hparams.cpp:208-234` |
| per-layer multiply | memory ctor loops `for il < n_layer` and makes `r_l[il]`, `s_l[il]`; total = `n_layer * (r + s)` | `src/llama-memory-recurrent.cpp:74-106`, `size_*_bytes()` 747-768 |
| `n_rows` | `mem_size * (1 + n_rs_seq)` rows per layer tensor | `src/llama-memory-recurrent.cpp:102` |
| `mem_size` / `size` | number of state cells; `max(1, cparams.n_seq_max)` from model | `src/llama-model.cpp:3283-3285` |
| cell -> row | snapshot `k` of cell `c` lives at row `k*mem_size + c` | `s_copy`: cpp:1363-1381; delta-net write offset cpp:136-152 |
| `n_rs_seq` | optional rollback snapshots per seq, **default 0**; memory rows widen to `(1+n_rs_seq)` | `h:74-78`, clamp `src/llama-context.cpp:192-197` |
| `used`/`head`/`n` | cells used, where the next ubatch is placed, cells covered by the current ubatch (`n = max-min+1`) | cpp:70-83, `find_slot` 515-724 |

In this tree `n_embd_s()` is **derived**, there is no generic "state size" metadata field:
`return ssm_d_state * ssm_d_inner;` (hparams.cpp:257), unless one of `wkv_head_size`,
`n_embd_head_kda`, `n_embd_head_la` is set (hparams.cpp:236-256). So a new arch either maps onto
`ssm_d_state`/`ssm_d_inner` (zero hparams diff, see section 3) or grows a hparams field.

`n_rs_seq` / rollback (`s_copy_main`, `s_copy_tail`):
- `n_rs_seq = 0` (the M2 default): one row per cell, no snapshot groups. Rollback to a mid-sequence
  point is not supported; `seq_rm` clears cells, `seq_add` just shifts positions.
- `n_rs_seq > 0`: each seq keeps `n_rs_seq` extra "state as it was k tokens ago" rows so a later
  batch can rewind. A ubatch of `t <= n_rs_seq+1` tokens writes snapshots `0..t-1`
  (`mem_cell::rs_max`, cpp:676; comment h:95-97); longer ubatches only guarantee the final state.
  The allocator forces the trailing `n_rs_seq+1` tokens of a seq into one ubatch
  (`split_equal(..., n_rs_seq+1)`, cpp:455). `rs_idx` (h:78, set_rs_idx cpp:420-433) is the
  per-seq rollback cursor used by `s_copy()` (cpp:1363-1381) to add `idx*size` to the source row.
- It is clamped off unless the arch opts in via `llm_arch_supports_rs_rollback()` (`arch.cpp:1395`):
  do **not** add TARDITS there for M2.

## 2. `build_rs(...)` semantics - the only state I/O API

```cpp
// src/llama-graph.h:1448-1459
ggml_tensor * build_rs(ggml_tensor * s, ggml_tensor * state_copy, ggml_tensor * state_copy_main,
                       int32_t state_size, int32_t n_seqs, uint32_t n_rs, uint32_t rs_head,
                       uint32_t rs_size, int32_t rs_zero,
                       const llm_graph_get_rows_fn & get_state_rows = nullptr) const;
// src/llama-graph.h:1462-1467 - the one an arch normally calls
ggml_tensor * build_rs(llm_graph_input_rs * inp, ggml_tensor * s,
                       int32_t state_size, int32_t n_seqs,
                       const llm_graph_get_rows_fn & get_state_rows = nullptr) const;
llm_graph_input_rs * build_rs_inp() const;                       // graph.h:1460
// context getters (src/llama-memory-recurrent.h:179-188, cpp:1335-1381)
uint32_t get_n_rs() const; uint32_t get_head() const; int32_t get_rs_z() const;
uint32_t get_size() const;
ggml_tensor * get_r_l(int32_t il) const; ggml_tensor * get_s_l(int32_t il) const;
int32_t s_copy(int i) const;
```

| piece | what it is |
|---|---|
| `s` | **whole cache tensor of one layer**, `mctx_cur->get_s_l(il)` (or `get_r_l(il)`): F32 `{n_embd_s, mem_size*(1+n_rs_seq)}`; each row is one seq's whole state |
| `state_size` | elements per row: `hparams.n_embd_s()` (or `n_embd_r()`) |
| `state_copy` | I32 `[n_rs]` **input**; `set_input` fills `data[i] = s_copy(i)` (`graph.cpp:495-508`, `:1215-1221`). `s_copy(i)` = source row for cell `head+i`: the seq's previous cell, or `rs_z` for a brand-new seq |
| `state_copy_main` | I32 `[n_seqs]` view of the first `n_seqs` entries (`graph.cpp:4096`) |
| `n_rs`, `rs_head`, `rs_size`, `rs_zero` | filled from the context by the wrapper (`get_n_rs`, `get_head`, `get_size`, `get_rs_z`), `graph.cpp:4113-4128` |
| return | **F32 `{state_size, n_seqs}`, contiguous, a fresh gather-copy** of each seq's previous state - *not* a view into the cache |
| side effect | row `rs_z` is zeroed every graph (`ggml_scale_inplace(..., 0)`, cpp:4047-4050); rows `n_seqs..n_rs-1` are copied back unchanged (cpp:4072-4077) |

Read vs write timing, and why it works when src row == dst row (normal for `mem_size == 1`):
`build_rs` emits `ggml_get_rows(states, state_copy)` (cpp:4063) as a real op, then returns a view of
that copy (cpp:4067-4070). The arch computes with the copy and only then appends
`ggml_cpy(new_state, view_of_get_s_l)`. The cpy depends on the returned tensor transitively, so the
gather always runs first. **This is exactly why `build_rs` is a gather and not a plain view** - if
you write into `get_s_l` before you have consumed the returned tensor (or cpy into the returned
tensor itself, which is a temporary) you corrupt the state.

Write-back, canonical form (rwkv7-base.cpp:104-115, mamba-base.cpp:127-136, delta-net-base.cpp:149):

```cpp
ggml_tensor * s_l = mctx_cur->get_s_l(il);
ggml_tensor * st  = build_rs(inp_rs, s_l, hparams.n_embd_s(), n_seqs);   // F32 [n_embd_s, n_seqs]
// reshape st, run the recurrence, finish with st_new (contiguous, same #elements)
ggml_tensor * dst = ggml_view_2d(ctx0, s_l, hparams.n_embd_s(), n_seqs, s_l->nb[1],
                                 (size_t) mctx_cur->get_head() * s_l->nb[1]);
ggml_build_forward_expand(gf, ggml_cpy(ctx0, st_new, dst));
```

`ggml_cpy` only requires equal `nelements` (`ggml/src/ggml.c:3652`), so a 4-D contiguous `st_new`
can be copied into the 2-D destination view; the destination rows are contiguous (cells
`head..head+n_seqs-1`). With `n_rs_seq > 0` the write must instead use a 3-D `view_3d` with
`nb3 = mem_size * row_size` and one copy per snapshot slot (delta-net-base.cpp:136-152) - out of
scope for M2.

First token / empty state: for a new sequence `cells[i].src < 0` so `cells[i].src0 = rs_z`
(cpp:696-708), `build_rs` zeroes that row, `get_rows` copies zeros. There is no special case in
the arch: the graph reads zeros, `S*gamma + kv` reduces to `kv`. `rs_z = -1` only if no unused cell
exists (then the view is zero-sized and the zeroing is a no-op).

## 3. Minimum an arch must add to be recurrent

| requirement | concrete edit | ref |
|---|---|---|
| arch identity | `LLM_ARCH_TARDITS` in `enum llm_arch`, `LLM_ARCH_NAMES` | done by Lead (`arch.h:186`, `arch.cpp:10`) |
| memory selection | `case LLM_ARCH_TARDITS: return true;` in `llm_arch_is_recurrent()` | `arch.cpp:1338-1350` |
| model class | `llama_model_tardits` + `llama_model_mapping()` case + `llama_model_rope_type()` no-rope | done by Lead (`model.cpp:45,3668`, `models.h:3152`) |
| per-layer flags | none: `is_recr_impl` is bulk-filled from `llm_arch_is_recurrent()` | `model.cpp:1545` (before `load_arch_hparams`, `model.cpp:1654`, so an arch may override later) |
| state size | make `hparams.n_embd_s() == 2*H*hs*hs*hd > 0` (RAT lvl1: 2*H*hs*hs) | `hparams.cpp:236-258` |
| rolling state | `n_embd_r()` may be 0 (RAT has no conv/token-shift). Zero-size `r_l` tensors are legal (`ggml_new_tensor_impl` accepts `ne0 == 0`, `ggml/src/ggml.c:1784-1813`; the buffer for a layer context is still non-zero because `s` is there). If it ever trips, set an unused non-zero `r` row instead | cpp:102-106 |
| metadata | standard keys already required by the base loader: `context_length`, `embedding_length`, `block_count`, `attention.head_count`; custom `tardits.arch/level/hyper_dim/norm_eps` via `ml.get_key(std::string,...)` (no `llm_kv` entry needed) | `model.cpp:1477-1490`; converter writes them |
| context / batch | **none**: `create_memory()` picks `llama_memory_recurrent` (F32/F32, `mem_size = max(1,n_seq_max)`, `n_rs_seq`) automatically; `init_batch` does `split_equal` so every ubatch has `equal_seqs()`; no KV-cache code runs | `model.cpp:3278-3288`, `memory cpp:437-470` |
| saver | do **not** wire it: add `case LLM_ARCH_TARDITS: return false;` in `llama_arch_supports_save()` (`arch.cpp:1487-1501`). The generic saver writes no `tardits.*` keys, so a save would not round-trip | see section 7 |

State-size decision for `hparams` (two options, pick one):

- **A (recommended, zero hparams diff).** In `llama_model_tardits::load_arch_hparams`, after the base
  keys are read, set the existing SSM fields from the metadata already in the GGUF:
  `hparams.ssm_d_inner = n_head; hparams.ssm_d_state = 2*hs*hs*hd;` (leave `ssm_d_conv = 0`).
  Then `n_embd_s() = ssm_d_state*ssm_d_inner = 2*H*hs*hs*hd` (RAT lvl1 = 2352 for `rat.yaml`,
  C=84 H=6 hs=14) and `n_embd_r() = 0`. No `llama-hparams.{h,cpp}` edit, no new GGUF key.
  Caveats: the GGUF/saver would describe it as `tardits.ssm.*`; and the multi-device meta-split
  branch `else if (hparams.is_recr(il))` at `model.cpp:808-828` divides by `ssm_d_state` - that code
  only runs for `LLAMA_SPLIT_MODE_TENSOR`/multi-device meta allocation, i.e. out of scope on CPU
  (v1), but it is why a dedicated field is cleaner long-term.
- **B (explicit).** Add `uint32_t n_embd_s_tt = 0;` (and `n_embd_r_tt` if needed) to
  `llama_hparams` (`llama-hparams.h:518` next to `n_embd_s()`), start `n_embd_s()` with
  `if (n_embd_s_tt) return n_embd_s_tt;`, and load it in `tardits.cpp`. Costs one upstream file pair
  (`src/llama-hparams.{h,cpp}`) that `devops/runtime.md` does not list in its patch surface (section 7).

RAT numbers: `n_embd_s = 2*H*hs*hs = 2352` f32 = 9.4 KiB per seq per layer; 8 layers = 75 KiB per
sequence of state, plus the same again if `n_rs_seq > 0`. State is F32 (`create_memory` passes
`GGML_TYPE_F32` for both r and s).

## 4. RAT state layout and the ggml op sequence

Level 1: `C = n_embd = H*hs`, `hd = 1`, `n = 2`. PyTorch state is `[B,H,hs_v,hs_k]` complex64
(= `2*H*hs*hs` f32). M2a already stores the ingest outer product as `[k, v, H]`
(`tardits.cpp` `rat_block`: `mul_mat(reshape_3d(k,1,hs,H), reshape_3d(v,1,hs,H))`); M2b keeps
that convention for the **stored** state (the state transposed relative to PyTorch), because then
`ggml_mul_mat` gives recall for free.

### State row layout (runtime-only; the state never comes from GGUF)

`hparams.n_embd_s() = 2*H*hs*hs`. Flat index inside one seq row:

```
idx = p*(hs*hs) + v*hs + k        p in [0,2H):  p <  H  -> real plane of head p
                                                  p >= H  -> imag plane of head (p-H)
```

so `build_rs(...)`'s `{n_embd_s, n_seqs}` reshapes to

```
ggml_tensor * S4 = ggml_reshape_4d(ctx0, st, hs, hs, 2*H, n_seqs);   // {k, v, plane*H, seq}
ggml_tensor * Sr = ggml_view_4d(ctx0, S4, hs, hs, H, n_seqs,
                                hs*4, hs*hs*4, S4->nb[3], 0);            // real planes
ggml_tensor * Si = ggml_view_4d(ctx0, S4, hs, hs, H, n_seqs,
                                hs*4, hs*hs*4, S4->nb[3], H*hs*hs*4);    // imag planes
```

With that layout:
- **recall = `ggml_mul_mat`**: `out[v,t,h,b] = sum_k S[k,v,h,b]*q[k,t,h,b]`, so
  `mul_mat(Sr {hs,hs,H,B}, q {hs,T,H,B})` -> `{hs,T,H,B}` and the same for `Si` (see below).
- **gamma needs no transpose**: GGUF `blk.i.attn_gamma.weight.{real,imag}` is `{hs*hs, H}`
  (torch `[H,hs_v,hs_k]` flattened, k innermost). `reshape_4d(gamma, hs, hs, H, 1)` is exactly
  the `[k,v,h]` elementwise rotor that the stored state uses; `ggml_mul` broadcasts over `n_seqs`
  (`ggml_can_repeat`, `ggml/src/ggml.c:1607-1615`).
- all ops stay <= 4-D, and only the recurrence loop is per token.

### One layer, T-token unroll (B = ubatch.n_seqs, T = ubatch.n_seq_tokens)

```
# 0) per-layer inputs - all tokens at once, as M2a does for T=1
x_r, x_i   = planes of cur after norm                      # {C, T*B}
q_r,i etc  = cmul_lin(...)                                 # {C, T*B} per plane
k_r4 = reshape_4d(k_r, 1, hs, H, T*B)                      # {1, hs, H, T*B}
# 1) ingest, batched over all tokens: kv[k,v,h,j] with j = b*T + t
kv_r = mul_mat(k_r4, v_r4) + mul_mat(k_i4, v_i4)           # {hs,hs,H,T*B}
kv_i = mul_mat(k_i4, v_r4) - mul_mat(k_r4, v_i4)           # {hs,hs,H,T*B}
#    (mul_mat with ne0=1 is a batched outer product; no out_prod needed)
# 2) state read
st   = build_rs(inp_rs, get_s_l(il), n_embd_s, B)          # {n_embd_s, B}
S4   = reshape_4d(st, hs, hs, 2*H, B); Sr = ...; Si = ...  # {hs,hs,H,B}
gr   = reshape_4d(gamma_re, hs, hs, H, 1);  gi = ...       # {hs,hs,H,1}
# 3) sequential update - NOT associativity-dependent, exact recurrence
Sr_c, Si_c = Sr, Si
for t in 0..T-1:
    kvr = view_4d(kv_r, hs,hs,H,B, hs*4, hs*hs*4, T*hs*hs*H*4, t*hs*hs*H*4)   # [k,v,h,b]
    kvi = view_4d(kv_i, ...)                                                   # same slice
    Sr_n = (Sr_c*gr - Si_c*gi) + kvr        # mul,mul,sub,add   [k,v,h,b]
    Si_n = (Sr_c*gi + Si_c*gr) + kvi        # mul,mul,add,add
    qr_t = view_4d(q_r, hs,1,H,B, hs*4, hs*4, q_r->nb[3], t*hs*H*4)            # [k,1,h,b]
    qi_t = view_4d(q_i, ...)
    o_r_t = mul_mat(Sr_n, qr_t) - mul_mat(Si_n, qi_t)      # {hs,1,H,B}
    o_i_t = mul_mat(Sr_n, qi_t) + mul_mat(Si_n, qr_t)      # recall with q on the right
    Sr_c, Si_c = Sr_n, Si_n
    o_r_t = scale(o_r_t, 1/sqrt(2*hs)); o_i_t = scale(o_i_t, ...)   # scale = 1/sqrt(n*hs)
    append o_r_t, o_i_t to output chains
out_r = concat(o_r_0 .. o_r_{T-1}, dim=1)                  # {hs,T,H,B}
out_i = concat(...)                                        # {hs,T,H,B}
out_r = reshape_2d(out_r, C, T*B); out_i = reshape_2d(...) # rows c = h*hs+v = torch flatten order
# 4) state write-back (once per ubatch; only the last S matters with n_rs_seq == 0)
S_new = concat(Sr_c, Si_c, dim=2)                          # {hs,hs,2H,B} contiguous
dst   = view_2d(get_s_l(il), n_embd_s, B, get_s_l(il)->nb[1], head*get_s_l(il)->nb[1])
ggml_build_forward_expand(gf, ggml_cpy(ctx0, S_new, dst))
# 5) out_proj / branch norm / residual / SAIL exactly as M2a, on {C, T*B}
```

Why the update is correct in the stored (transposed) layout: `cd_mul` is elementwise, so
`S_store_new = (Sr + i Si)(gr + i gi) + kv` term by term, with
`kv = v (x) conj(k)` evaluated at `[k,v]` as `(v_r+i v_i)(k_r - i k_i)`:
`kv_r = k_r v_r + k_i v_i`, `kv_i = k_i v_r - k_r v_i` - exactly the two `mul_mat` pairs above.
Recall uses `q` on the right: `S (x) q = (Sr q_r - Si q_i) + i(Sr q_i + Si q_r)`.
`gamma` is applied on the **right** (`_decay_add`), and |gamma| may exceed 1: never renormalise.

Notes: `n_embd_r() = 0` means `get_r_l`/`build_rs(..., n_embd_r(), ...)` are never called -
skip the conv path entirely. For `n_rs_seq > 0` this layout needs per-token snapshot writes
(slot offsets `k*mem_size*row_size`), which is why M2 stays at `n_rs_seq = 0`. A fused `rat_step`
op can replace the loop later; it is not needed for correctness.

## 5. Running it for parity (44-token prefill, then decode)

- A pure recurrent arch works through `llama_decode`/`llama-cli` exactly like mamba/rwkv: no KV
  cache, state lives in `llama_memory_recurrent`. `llama-cli -m x.gguf -p <44 chars> -n 1
  --temp 0 --top-k 1` is the smoke test; for numbers use the C API (batch with `logits` only on the
  last prefill token, then one `llama_decode` per token) and compare with the Python `step` path -
  **not** with `forward`/scan (devops/tardits.md #23).
- 44 prefill tokens with default `n_ubatch = 512` -> one ubatch, `T=44, B=1`: the graph unrolls the
  recurrence 44 times internally. This is the path the parity test must cover first.
- Multi-ubatch: set `n_ubatch = 16` -> 3 ubatches (`16,16,12`), one `llama_decode` call still does
  everything; state is carried cell-to-cell by `find_slot` (`src`/`src0`) and `build_rs`. Compare
  both settings: results must agree with a straight 44-step Python `step` run.
- Batch-splitting caveat: `llama_memory_recurrent::init_batch` uses `split_equal`, so every ubatch
  has `equal_seqs()` and the last cell is contiguous. Do not hand-craft ragged batches; if you do,
  the splitter rearranges them and positions must still be consecutive per seq (a non-consecutive
  pos logs a warning in `find_slot`, cpp:665-673).
- State-reuse caveats: `seq_rm`/`seq_cp`/`seq_add` operate on whole cells; there is no partial
  rollback at `n_rs_seq = 0` (do not test KV-shift style rewind). `llama_set_causal_attn(ctx,false)`
  is irrelevant (no mask). Graph reuse is not a hazard: `llm_graph_input_rs::can_reuse` requires the
  same `head`/`rs_z`/`n_rs` (`graph.cpp:511-526`) and `head` normally moves each decode.
- `n_seq_max`: for parity keep 1 (one cell, `mem_size == 1`, src == dst - the gather-then-write
  ordering is exercised). Multi-seq needs equal tokens per sequence per ubatch and is fine but not
  needed for M2.
- Positions: prefill at pos 0..43, then pos 44.. - `find_slot` only wants the pos to continue.
- `llama_state_seq_save/load` do work for recurrent memory (`state_write`/`state_read`,
  `memory-recurrent.cpp:783-895`), but with `n_rs_seq = 0` only whole-cell states; skip in M2.
- No lora/cvec/pooling paths in this graph; keep `logits` for all T during prefill initially (small
  model) or select with `res->get_inp_out_ids()` as the other archs do (M2a already ends on
  `res->t_logits`, extend it to `T*B` columns then `get_rows`).

## 6. Minimum files an arch touches for recurrent support

| file | edit | status |
|---|---|---|
| `src/llama-arch.h` | `LLM_ARCH_TARDITS`; `LLM_TENSOR_ATTN_GAMMA/ROPE_THETA/ROPE_AXIS` | Lead done |
| `src/llama-arch.cpp` | `LLM_ARCH_NAMES`, `LLM_TENSOR_NAMES`, `LLM_TENSOR_INFOS` | Lead done |
| `src/llama-arch.cpp` | `case TARDITS: return true;` in `llm_arch_is_recurrent()` (1338); `case TARDITS: return false;` in `llm_arch_supports_save()` (1487) | **TODO (M2b)** |
| `src/llama-model.cpp` | `llama_model_mapping` case, `llama_model_rope_type` = NONE | Lead done; `create_memory` needs no edit |
| `src/models/models.h` | `llama_model_tardits` + layer struct | Lead done |
| `src/models/tardits.cpp` | hparams/tensors/graph; set state size (option A/B), add `build_rs_inp()` + `build_rs` + recurrence loop + `ggml_cpy` write-back | **M2b work** |
| `src/llama-hparams.{h,cpp}` | only for option B (section 3) | optional |
| `tests/test-llama-archs.cpp` | `arch_supported()` must return false for TARDITS until a fixture writes `tardits.*` keys and state-size keys, otherwise the test builds a model that fails to load and the suite goes red (`tests/test-llama-archs.cpp:1075-1123`, loop 1645, save path 1166) | **TODO (1 line + comment)** |
| `tests/CMakeLists.txt` + new parity test | only when the parity test lands | later |
| `ggml/**` | none for level 1 | - |
| `src/llama-model-saver.cpp` | leave alone (disabled via `llm_arch_supports_save`) | - |

CI: `test-llama-archs` iterates `llama_arch_all()` (`llama-arch.cpp:1314-1321`), so merely adding
the enum makes the new arch part of the run; either exclude it in `arch_supported()` or add a full
fixture (generic keys + `tardits.*` keys + tensor shapes + a `gamma` filler that keeps the rotor
bounded; the default `fill_normal` would explode the recurrence). `llama_arch_supports_save` gates
the `-o` save mode. No other test enumerates archs automatically.

## 7. Where this differs from / sharpens `devops/runtime.md`

1. `runtime.md` "RAT state in llama.cpp" says `[H,hs,hs,hd]` complex = `[H,hs,hs,2*hd]` f32. At
   level 1 that is `2*H*hs*hs` f32/layer, which matches sections 1 and 4 of this file; the note is
   correct, just make sure "complex64" is read as *2 f32 per hypercomplex component*, so total is
   `2*H*hs*hs*hd` f32.
2. `runtime.md` says state size "comes from `n_embd_s()` in `src/llama-hparams.*`" but its patch
   surface table does **not** list `src/llama-hparams.{h,cpp}`. In this tree `n_embd_s()` is
   derived from `ssm_d_state*ssm_d_inner`, so either use the mapping (option A, no hparams diff) or
   add the hparams file pair to the patch surface (option B). Pick one before M2b.
3. `runtime.md` lists `src/llama-model-saver.cpp` as an expected edit. Recommend **not** touching
   it: the generic saver cannot emit `tardits.arch/level/hyper_dim`, so a save/reload round-trip
   would break anyway; disable save via `llama_arch_supports_save()` instead (one line in
   `llama-arch.cpp`).
4. `runtime.md` does not mention that `test-llama-archs` auto-includes every new enum and will
   fail on a missing fixture; see section 6.
5. `runtime.md`'s "Template: `mamba2.cpp`" is only the loader in this tree; the reusable graph code
   is `mamba-base.cpp` (`build_mamba2_layer`), plus `delta-net-base.cpp` for a 4-D state and
   per-snapshot write-back.
6. One arch string for both families (as `runtime.md` requires) means `llm_arch_is_recurrent()`
   must flip to `llm_arch_is_hybrid()` when M3 adds HyperFormer (attention needs a KV cache while
   RAT needs recurrent cells): set `hparams.is_recr_impl[il]` per layer from `tardits.arch` in
   `load_arch_hparams` (it runs after the bulk fill at `model.cpp:1545`). M2-only is fine as
   recurrent; flag this for M3 instead of being surprised by it.
7. `runtime.md`'s M2 pseudocode writes `S = cd_mul(S, gamma) + kv` and `out = sum_k cd_mul(S,q)`.
   Correct, but with a stock-op graph the state must be *stored* transposed (`[k,v]`) for
   `ggml_mul_mat`; that is a runtime choice, the GGUF is unaffected, and `gamma` needs no transpose
   (section 4).
