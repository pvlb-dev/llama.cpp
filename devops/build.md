# Build - toolchain, commands, tests

Verified on `t14btw`, 2026-11-11: cmake 4.4.5, ninja 1.13.2, **gcc 16.2.1**, 12 cores,
CPU-only (no CUDA, no ROCm/Vulkan device nodes). Map: [`../AGENTS.md`](../AGENTS.md).
Android: [`android.md`](android.md). C++ learning loop: [`cxx.md`](cxx.md).

## First build (CPU-only) - verified

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build -j 6
./build/bin/llama-cli --version
```

| Fact | Value |
|---|---|
| configure | ~5 s, no errors |
| first full build | **13m13s wall**, 63m33s CPU, `-j 6`, gcc 16.2.1 |
| warnings | pre-existing upstream only, e.g. `tests/test-backend-ops.cpp` `-Wdeprecated-enum-enum-conversion`; no errors |
| `llama-cli --version` | `version: 0.9.0-dev (build 12301, commit 956591f45)`, `built with GNU 16.2.1 for Linux x86_64` |
| ggml | vendored in-tree (`ggml/`, no submodule), version 0.29.0, same commit |
| build dir | 152 MiB, ~424 ninja targets (libs + all tools + tests) |
| backend detected | CPU (x86, AVX), OpenMP 5.2; OpenSSL 3.6.5 found |

- `-DLLAMA_CURL=OFF` is a deprecated no-op in this snapshot (harmless; only warning is
  "ccache not found"). Dependencies are vendored, so the build needs no network at all.
  `-DLLAMA_BUILD_BORINGSSL=ON` (used by upstream's Android CI, not by us) is the one option that
  fetches from the network.
- `-DGGML_CUDA=OFF -DGGML_VULKAN=OFF` are explicit no-ops on this box but keep the intent
  visible in scripts.
- If you only need one binary, build the target, not `all`:
  `cmake --build build --target llama-cli -j 8` (after the libs exist, this is seconds to a
  couple of minutes). Rebuilds are incremental.
- `GGML_NATIVE` defaults ON (native CPU); keep it for this box, turn it OFF for Android/portable.

Binaries land in `build/bin/`: the unified `llama` binary (`llama cli`, `llama serve`), the
classic per-tool binaries (`llama-cli`, `llama-server`, `llama-quantize`, `llama-bench`,
`llama-tokenize`, `llama-perplexity`, ...) and the `test-*` binaries; shared libs in
`build/bin/` and `build/ggml/src/`. Default is shared libs - add `-DBUILD_SHARED_LIBS=OFF` for
a static build (container/Android).

## Tests

```bash
cd build && ctest --output-on-failure -j 8     # 72 registered tests on this tree
```

- `tests/test-backend-ops` - op-level numeric correctness; add a case for every new ggml op.
- `tests/test-llama-archs` - catches missing arch enum/name/list registration; run after every
  arch change. Verified: `Summary: all 151 test(s) passed`.
- Tokenizer tests need the tracked vocab files under `models/ggml-vocab-*.gguf`.
- Our parity test (M2+) will run as `ctest -R tardits`.

## Options we care about

| Option | Why |
|---|---|
| `LLAMA_CURL` | OFF for a hermetic build; ON only if you want model download inside the CLI |
| `GGML_NATIVE` | ON here, **OFF** for Android/cross-build or portable binaries |
| `GGML_OPENMP` | ON here (5.2); OFF for Android (CMake cannot ship the OpenMP dep) |
| `GGML_CPU_KLEIDIAI` | Android arm64: Q4_0/i8mm speed (M5, see `docs/build.md#arm-kleidiai`) |
| `LLAMA_SANITIZE_ADDRESS` / `LLAMA_SANITIZE_UNDEFINED` | debug build for new kernels |
| `CMAKE_BUILD_TYPE` | `Release` default; `Debug` for gdb |
| CUDA / Vulkan / HIP / SYCL | not available on this box - do not enable |

## Rebuild loop (the C++ workflow)

1. Edit; `cmake --build build --target llama-cli -j 8`; run with a tiny GGUF.
2. New file in `src/models/`: re-run the `cmake -B build ...` configure step once - the model
   sources are collected with `file(GLOB ...)` (not `CONFIGURE_DEPENDS`), so a fresh file is
   invisible to ninja until the next configure.
3. Before pushing: full build + `ctest -j 8`, and `test-llama-archs` if the arch table changed.
4. Upstream merge: reconfigure, full build, full ctest, `git diff upstream/master --stat`.

## Toolbox on the box

- `gdb` available; **no** lldb, valgrind, ccache, clang/clangd (gcc toolchain only).
- `uv 0.13.7` (torch env recipe: [`gguf-bridge.md`](gguf-bridge.md)).
- NDK r28c + adb under `/opt/android-sdk` ([`android.md`](android.md)).
- Do not commit `build/`; upstream `.gitignore` covers `/build*` and `/build-*`.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `ninja: error: unknown target` for a new file | configure step not re-run after adding a `src/models/*.cpp` |
| arch not found at runtime, file loads in `gguf-dump` | arch enum/name map or `llama_model_mapping()` case missing - run `test-llama-archs` |
| op not implemented / falls back | backend `supports_op` - CPU first; GPU backends fall back to CPU |
| OOM during build | 30 GiB RAM, `-j 6` is safe; `-j 12` also worked in practice but leave room for the desktop |
| slow `git status` on 4k files | normal; full tree + 690 MiB `.git` |
