# C++ - getting from "some C 10 years ago" to this codebase

Master's background is a C tutorial a decade ago; the target is llama.cpp - deliberately
plain, dependency-light C++17. This page is the shortest honest path. The map is
[`../AGENTS.md`](../AGENTS.md); upstream's own contributing guide is vendored at
[`reference/upstream-AGENTS.md`](reference/upstream-AGENTS.md).

## The mindset that saves you

- **Read before writing.** Most "new arch" work is copying an existing pattern, not inventing.
  Read the nearest model file end to end, then edit. Upstream says the same.
- **Build and test after every small change.** C++ fails loudly at compile time (good) and
  silently at run time (undefined behaviour, wrong strides, wrong dtype). A 30-line change
  that still builds is worth more than a 600-line change that "should work".
- **The hard part is not syntax, it is data layout.** ggml tensors do not look like PyTorch
  tensors (see below). Most porting bugs are shape/stride/dtype bugs.
- **You own the design.** For a private fork that is a style expectation, not a license: if
  you cannot explain a line, do not commit it (upstream's rule, good for us too).

## Relearn, in this order (a weekend, not a course)

1. References vs pointers (`const T &`), `const` correctness - llama.cpp passes `const &` everywhere.
2. `struct` + constructors + RAII; why there is no `new`/`delete` in this codebase (tensors
   are `ggml_tensor *` owned by a context; buffers are `std::vector`).
3. `std::vector`, `std::string`, `std::array`, `std::span`-style views - enough to read code.
4. `enum class` and `switch` over the arch enum - that is where our `tardits` arch shows up.
5. CMake at the level of "which target, which option, where is the binary" - see
   [`build.md`](build.md).
6. Templates only at reading level (`std::is_same`, `static_assert`, `ggml_*` overloads);
   you will call them, not write them.

Skip for now: move semantics rabbit holes, custom allocators, `constexpr` metaprogramming,
exception design (llama.cpp barely uses exceptions).

## Reading order in this repo

| # | File | Why |
|---|---|---|
| 1 | `src/llama-arch.h`, `src/llama-arch.cpp` | `llm_arch` enum, name maps, tensor-name map - our arch is added here |
| 2 | `docs/development/HOWTO-add-model.md` | the canonical recipe (also in `skills/add-new-model/SKILL.md`) |
| 3 | `src/models/llama.cpp` | the simplest complete arch: norm, qkv, rope, attn, mlp, output |
| 4 | `src/models/rwkv7.cpp`, `mamba2.cpp`, `qwen3next.cpp`, `delta-net-base.cpp` | recurrent / linear-attention arches - our RAT template, with `build_rs` state I/O |
| 5 | `src/llama-graph.h` / `src/llama-graph.cpp` | reusable helpers: `build_attn`, `build_mlp`, `build_norm`, `build_lora_mm`, `build_rs` |
| 5 | `src/llama-model.cpp`, `src/llama-model-loader.cpp` | model mapping, hparam loading, tensor loading |
| 6 | `ggml/include/ggml.h` | the complete op vocabulary; check here before inventing an op |
| 7 | `examples/eval-callback/` | dumps the eval graph - the fast way to see what your graph actually does |
| 8 | `gguf-py/gguf/` + `conversion/` | the converter side (we write a standalone one, see [`gguf-bridge.md`](gguf-bridge.md)) |

Read a real "add arch" diff once: `git log --oneline upstream/master -- src/models/ | head`
then `git show <sha>` for a small model. It is usually 2 files + converter + name maps.

## Debugging toolkit (installed on this box: gdb)

```bash
cmake -B build-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build-debug -j 8
gdb --args ./build-debug/bin/llama-cli -m models/tardits/x.gguf -p "hello" -n 8
```

- Address / undefined-behaviour sanitizers: configure with `-DLLAMA_SANITIZE_ADDRESS=ON`,
  `-DLLAMA_SANITIZE_UNDEFINED=ON` (`ggml/` has the same options). Use for any new kernel.
- `llama-cli -v` / `-lv` and `examples/eval-callback` show graph building and tensor shapes.
- `gguf-dump models/tardits/x.gguf` (from `gguf-py`) is the ground truth for what the file
  contains; run it before blaming the loader.
- `tests/test-backend-ops` checks ggml op implementations; `tests/test-llama-archs` catches
  the "forgot to register the arch in one of the maps" class of CI failure.
- Parity harness is ours to build: dump PyTorch goldens, compare in C++ with a tolerance
  (see [`runtime.md`](runtime.md)).

## Traps that will bite a C person

| Trap | What actually happens |
|---|---|
| **ggml dims are reversed** | A PyTorch `[out, in]` weight is ggml `ne = {in, out}`. Rows are `ne[0]`. `ggml_n_dims`/`ggml_nelements` over this |
| **Strides/views** | `ggml_view_*` gives you a tensor that is not contiguous; many ops require contiguity. When unsure, `ggml_cont()` and re-check |
| **dtype** | f32/f16/bf16/quantized are different tensors; our complex data is f32 pairs. Do not silently mix |
| **No bounds checks** | `GGML_ASSERT` only where upstream put it. Out-of-bounds reads are crashes or garbage, not exceptions |
| **Integer widths** | `int64_t` for tensor sizes, `int` for indices, `size_t` for vector sizes; narrowing quietly truncates |
| **Float comparison** | Never bit-exact against PyTorch. Use max-abs / relative tolerance, documented per test |
| **Graph is static per step** | You write the forward explicitly, with fixed tensor shapes per decode step; no autograd, no dynamic shapes |
| **Memory** | Tensors live in a ggml context/backend buffer; do not `free` them. Copies are explicit |
| **ASCII only in code** | Upstream style: no `->`, `...`, `x` with unicode, no em-dash in comments. Keep it plain |

## First C++ milestones (each one is a reviewable commit)

RAT level 1 first - it needs no attention/rope machinery, and its Python reference is the
`step` recurrence, which makes a tight parity loop easy.

1. **Skeleton arch**: `tardits` in the arch enum/name maps; load metadata from the converted
   GGUF; build a graph of token embedding -> output norm -> output for RAT; print logits for
   one fixed token. Check: matches PyTorch for the same 1-token input, max-abs `< 1e-4`.
2. **Complex linears**: split planes, 4 `MUL_MAT` per complex projection, bias; parity against
   the Python layer for fixed random inputs (a scratch C++/python pair, not the full model).
3. **One RAT layer step**: `v (x) conj(k)`, decay update with `gamma`, recall, SAIL, branch
   norm. Compare the state and logits against `RAT.step` for one token - this is the core of
   the port.
4. **Full RAT forward + greedy 8 tokens**: unroll steps for prefill; reproduce
   `[0, 42, 65, 78, 14, 0, 17, 16]` on the 44M checkpoint (goldens in `tardits2gguf/`).
5. **HyperFormer level 1**: GyRoPE rotors, real-channel attention + KV cache, SAIL planes;
   parity per config.
6. **Levels 2-4**: the `cd_mul` op and spread matrices, looser tolerances.

Do not start 5-6 before 1-4 are green - they are how you learn the codebase with a tight loop.
