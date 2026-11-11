// Prefill parity + generation harness for the TARDITS arch.
//
// build (from the repo root):
//   g++ -O2 -std=c++17 -Iinclude -Iggml/include tardits2gguf/tools/tardits_prefill.cpp \
//       -o build/tardits_prefill -Lbuild/bin -lllama -lggml -lggml-base -Wl,-rpath,$PWD/build/bin
// run:
//   ./build/tardits_prefill models/tardits/rat45m.gguf \
//       ~/Projects/Deeps/LinA/.cache/kaggle/prep-out/fineweb/vocab.txt \
//       "The quick brown fox jumps over the lazy dog." \
//       tardits2gguf/goldens/rat45m_last.f32 44
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

static std::vector<char> read_vocab(const char * path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "FAIL: vocab %s\n", path); exit(1); }
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s model.gguf vocab.txt prompt golden_last.f32 n_ubatch\n", argv[0]);
        return 2;
    }
    const std::vector<char> vocab_chars = read_vocab(argv[2]);
    const std::string prompt = argv[3];
    const int n_ubatch = atoi(argv[5]);

    std::vector<llama_token> tokens;
    for (char c : prompt) {
        auto it = std::find(vocab_chars.begin(), vocab_chars.end(), c);
        if (it == vocab_chars.end()) { fprintf(stderr, "FAIL: char %c not in vocab\n", c); return 1; }
        tokens.push_back((llama_token) (it - vocab_chars.begin()));
    }
    const int n_prompt = (int) tokens.size();
    printf("prompt tokens: %d, n_ubatch: %d\n", n_prompt, n_ubatch);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "FAIL: model load\n"); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048; cp.n_batch = std::max(n_prompt, 32); cp.n_ubatch = n_ubatch; cp.n_seq_max = 1; cp.n_threads = 8;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "FAIL: context\n"); return 1; }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    // prefill
    llama_batch batch = llama_batch_init(n_prompt, 0, 1);
    for (int i = 0; i < n_prompt; ++i) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = (i == n_prompt - 1);
    }
    batch.n_tokens = n_prompt;
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "FAIL: prefill decode\n"); return 1; }
    const float * logits = llama_get_logits_ith(ctx, n_prompt - 1);

    // compare against the Python step-path golden
    std::ifstream gf(argv[4], std::ios::binary);
    if (!gf) { fprintf(stderr, "FAIL: golden %s\n", argv[4]); return 1; }
    std::vector<float> golden(n_vocab);
    gf.read(reinterpret_cast<char *>(golden.data()), (std::streamsize) (golden.size() * sizeof(float)));
    double max_abs = 0.0;
    int argmax_cpp = 0, argmax_gold = 0;
    for (int i = 0; i < n_vocab; ++i) {
        max_abs = std::max(max_abs, (double) std::fabs(logits[i] - golden[i]));
        if (logits[i] > logits[argmax_cpp]) argmax_cpp = i;
        if (golden[i] > golden[argmax_gold]) argmax_gold = i;
    }
    printf("prefill(last): max_abs_diff=%.3e argmax cpp=%d golden=%d\n", max_abs, argmax_cpp, argmax_gold);

    // greedy continuation: exercises state write/read across llama_decode calls
    std::vector<int> greedy;
    std::vector<float> last(logits, logits + n_vocab);
    for (int step = 0; step < 8; ++step) {
        auto it = std::max_element(last.begin(), last.end());
        const int tok = (int) (it - last.begin());
        greedy.push_back(tok);

        llama_batch b1 = llama_batch_init(1, 0, 1);
        b1.token[0] = tok; b1.pos[0] = n_prompt + step; b1.n_seq_id[0] = 1; b1.seq_id[0][0] = 0; b1.logits[0] = 1;
        b1.n_tokens = 1;
        const int rc = llama_decode(ctx, b1);
        llama_batch_free(b1);
        if (rc != 0) { fprintf(stderr, "FAIL: decode step %d\n", step); return 1; }
        logits = llama_get_logits_ith(ctx, 0);
        last.assign(logits, logits + n_vocab);
    }
    printf("greedy 8:");
    for (int t : greedy) printf(" %d", t);
    printf("\n");

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return (max_abs < 1e-3) ? 0 : 1;
}
