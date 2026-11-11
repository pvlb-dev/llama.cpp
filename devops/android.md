# Android - phone targets

Phase 3 (M5). The integration target is **WhaleDroid**, and the first goal is a cross-built
runnable binary - not an app rewrite. Map: [`../AGENTS.md`](../AGENTS.md); quant/open questions:
[`state.md`](state.md); build basics: [`build.md`](build.md).

## Where the app is

`dshwd/whaledroid` ("dsh on Android"), working tree `~/Projects/Deeps/whaledroid`
(brainstorm phase). Its decided architecture:

- the app runs a **local `llama-server`** and dsh talks to it over OpenAI-compatible HTTP as a
  preconfigured provider entry; settings live in a native sidebar, not in dsh;
- **CPU only** - Adreno Vulkan/OpenCL breaks llama.cpp compute shaders; ARM CPU + KleidiAI,
  `Q4_0` default quant (their `devops/inference.md` and `devops/local-inference.md`);
- target phone class: 12 GB RAM, so a 12k - 842k parameter TARDITS model is trivial in size -
  the demo value is the architecture, not the model size.

So the minimal integration is: **build our fork's `llama-server` for arm64, get it onto the
phone, point WhaleDroid's provider at it.** No JNI needed for the server path.

## Toolchain on this box (verified)

| Tool | Where |
|---|---|
| NDK r28c (`28.2.13676358`, clang 19.0.1) | `/opt/android-sdk/ndk-bundle` (set `ANDROID_NDK`; not exported by default) |
| NDK used by upstream CI | `29.0.14206865` - newer; we pin **r28c** locally, switch only if a build needs it |
| adb / platform-tools | `/opt/android-sdk/platform-tools/adb` |
| CMake 4.4.5 + Ninja | host, already used for the CPU build |

## Cross-build (from the verified `docs/android.md` of the tree)

```bash
export ANDROID_NDK=/opt/android-sdk/ndk-bundle
cmake -B build-android -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a \
  -DANDROID_PLATFORM=android-28 \
  -DGGML_NATIVE=OFF \
  -DGGML_OPENMP=OFF \
  -DGGML_LLAMAFILE=OFF \
  -DLLAMA_OPENSSL=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-android -j 8
```

- `GGML_NATIVE=OFF` is required (host CPU is not the target). The configure step with these
  flags was verified on this box; the full cross-build is M5 work.
- `-DLLAMA_BUILD_BORINGSSL=ON` (upstream CI) fetches BoringSSL over the network - we do not
  need it (`LLAMA_OPENSSL=OFF`).
- KleidiAI (Q4_0/i8mm on ARM): add `-DGGML_CPU_KLEIDIAI=ON` (see `docs/build.md#arm-kleidiai`);
  verify runtime dispatch on device, and that phones without i8mm still run (slow is OK).
- Deploy for a smoke test:
  ```bash
  adb shell "mkdir -p /data/local/tmp/llama.cpp"
  adb push build-android/bin build-android/lib /data/local/tmp/llama.cpp/
  adb push models/tardits/rat-v1.gguf /data/local/tmp/llama.cpp/
  adb shell "cd /data/local/tmp/llama.cpp && LD_LIBRARY_PATH=lib ./bin/llama-cli -m rat-v1.gguf -p 'ROMEO:' -n 32"
  ```
- In-process alternative: the tree ships an Android binding at `examples/llama.android`
  (Kotlin, `GgufMetadataReader` / `InferenceEngine` / `AiChat`, Arm AI Chat reference app). Use
  it only if WhaleDroid ever wants in-process inference instead of the server provider.

## What changes for our arch

- The device binary must be **built from our fork** (custom `tardits` arch) - a stock llama.cpp
  release will refuse the GGUF. Keep our build instructions and pinned commit in
  [`upstream.md`](upstream.md); the app ships/loads our binary.
- **Quantization is open** ([`state.md`](state.md) Q3): f32/f16 weights first; stock int quants
  of split complex pairs are untested - the safe claim is "runs", not "Q4_0 is fast". Measure
  before promising, per WhaleDroid's evidence-first rule.
- **Char-level tokenizer** means chat text outside the training charset is unknown - either
  accept it for the demo or move to a byte-level vocab before chat use (Q2).
- Everything is little-endian arm64, f32; no intrinsics in our code - the NDK clang must accept
  it unchanged (`GGML_NATIVE=OFF` exposes any accidental host-specific code).

## Acceptance for M5

1. `build-android` produces `llama-server` (and `llama-cli`) for arm64-v8a.
2. A device (POCO X7 Pro or emulator) loads a converted TARDITS GGUF and generates characters.
3. WhaleDroid's local provider points at the server; model appears in its sidebar.
4. i8mm/KleidiAI dispatch verified on device, fallback documented; any quant claim has numbers.
