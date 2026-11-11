// Tiny parity harness for the TARDITS arch: decode one token id and compare the
// logits against a raw float32 golden (see tardits2gguf/goldens/).
//
// build (from the repo root):
//   g++ -O2 -std=c++17 -Iinclude -Iggml/include tardits2gguf/tools/tardits_parity.cpp \
//       -o build/tardits_parity -Lbuild/bin -lllama -lggml -lggml-base -Wl,-rpath,$PWD/build/bin
// run:
//   ./build/tardits_parity models/tardits/rat45m.gguf 52 tardits2gguf/goldens/rat45m_t0.f32
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model.gguf token_id golden.bin\n", argv[0]); return 2; }
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "FAIL: model load\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    printf("loaded: n_vocab=%d\n", n_vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 16; cp.n_batch = 1; cp.n_seq_max = 1; cp.n_threads = 4;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "FAIL: context\n"); return 1; }

    llama_token tok = (llama_token) atoi(argv[2]);
    llama_batch batch = llama_batch_get_one(&tok, 1);
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "FAIL: decode\n"); return 1; }

    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) { fprintf(stderr, "FAIL: logits\n"); return 1; }

    FILE * f = fopen(argv[3], "rb");
    if (!f) { fprintf(stderr, "FAIL: golden open\n"); return 1; }
    std::vector<float> golden(n_vocab);
    const size_t n = fread(golden.data(), sizeof(float), n_vocab, f);
    fclose(f);
    if (n != (size_t) n_vocab) { fprintf(stderr, "FAIL: golden size %zu != %d\n", n, n_vocab); return 1; }

    double max_abs = 0.0, max_rel = 0.0;
    int argmax_cpp = 0, argmax_gold = 0;
    for (int i = 0; i < n_vocab; ++i) {
        max_abs = std::max(max_abs, (double) std::fabs(logits[i] - golden[i]));
        max_rel = std::max(max_rel, (double) std::fabs(logits[i] - golden[i]) / (std::fabs(golden[i]) + 1e-6));
        if (logits[i]  > logits[argmax_cpp])  argmax_cpp  = i;
        if (golden[i]  > golden[argmax_gold]) argmax_gold = i;
    }
    printf("cpp    logits[0..4]: %.6f %.6f %.6f %.6f %.6f (argmax %d)\n", logits[0], logits[1], logits[2], logits[3], logits[4], argmax_cpp);
    printf("golden logits[0..4]: %.6f %.6f %.6f %.6f %.6f (argmax %d)\n", golden[0], golden[1], golden[2], golden[3], golden[4], argmax_gold);
    printf("max_abs_diff=%.3e max_rel_diff=%.3e\n", max_abs, max_rel);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return (max_abs < 1e-3) ? 0 : 1;
}
