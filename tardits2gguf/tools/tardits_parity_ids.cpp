// Parity harness for a BPE-tokenized checkpoint: feed raw token ids, compare the
// last-token logits against a raw f32 golden (shape [V]).
//
// usage: tardits_parity_ids model.gguf ids.bin golden.f32
// ids.bin: int32[n] (little endian). golden.f32: float32[n_vocab] from the Python reference
// (full-window forward, last token).
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static std::vector<int32_t> read_ids(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f) / 4; fseek(f, 0, SEEK_SET);
    std::vector<int32_t> ids(n);
    if (fread(ids.data(), 4, n, f) != (size_t) n) { fprintf(stderr, "short read %s\n", path); exit(1); }
    fclose(f);
    return ids;
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model.gguf ids.bin golden.f32\n", argv[0]); return 1; }
    const char * model_path = argv[1];
    const char * ids_path   = argv[2];
    const char * gold_path  = argv[3];

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "FAIL: model load\n"); return 1; }

    auto cp = llama_context_default_params();
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const auto ids = read_ids(ids_path);
    const int n = (int) ids.size();
    cp.n_ctx = n + 8; cp.n_batch = n; cp.n_ubatch = n; cp.n_seq_max = 1; cp.n_threads = 8;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "FAIL: context\n"); return 1; }

    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; ++i) {
        batch.token[i] = ids[i]; batch.pos[i] = i;
        batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0; batch.logits[i] = (i == n - 1);
    }
    batch.n_tokens = n;
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "FAIL: decode\n"); return 1; }

    const float * logits = llama_get_logits_ith(ctx, n - 1);
    std::vector<float> gold(n_vocab);
    FILE * f = fopen(gold_path, "rb");
    if (!f || fread(gold.data(), 4, n_vocab, f) != (size_t) n_vocab) { fprintf(stderr, "FAIL: golden\n"); return 1; }
    fclose(f);

    float max_abs = 0.0f; int arg_cpp = 0, arg_gold = 0;
    for (int i = 0; i < n_vocab; ++i) {
        max_abs = std::max(max_abs, std::fabs(logits[i] - gold[i]));
        if (logits[i] > logits[arg_cpp]) arg_cpp = i;
        if (gold[i]   > gold[arg_gold]) arg_gold = i;
    }
    if (argc > 4) {
        FILE * of = fopen(argv[4], "wb");
        if (of) { fwrite(logits, 4, n_vocab, of); fclose(of); }
    }

    printf("ids %d  max_abs_diff=%.3e  argmax cpp=%d golden=%d\n", n, (double) max_abs, arg_cpp, arg_gold);
    printf("cpp  first5: %.4f %.4f %.4f %.4f %.4f\n", logits[0], logits[1], logits[2], logits[3], logits[4]);
    printf("gold first5: %.4f %.4f %.4f %.4f %.4f\n", gold[0], gold[1], gold[2], gold[3], gold[4]);
    printf(max_abs < 1e-4f && arg_cpp == arg_gold ? "PASS\n" : "FAIL\n");
    llama_batch_free(batch); llama_free(ctx); llama_model_free(model); llama_backend_free();
    return (max_abs < 1e-4f && arg_cpp == arg_gold) ? 0 : 1;
}
