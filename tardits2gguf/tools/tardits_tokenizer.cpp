// Tokenizer parity harness: exact llama.cpp ids + detokenization for a batch of
// UTF-8 strings, compared against a HuggingFace tokenizer by check_tokenizer.py.
//
// build (from the repo root):
//   g++ -O2 -std=c++17 -Iinclude -Iggml/include tardits2gguf/tools/tardits_tokenizer.cpp \
//       -o build/tardits_tokenizer -Lbuild/bin -lllama -lggml -lggml-base \
//       -Wl,-rpath,$PWD/build/bin
// run:
//   ./build/tardits_tokenizer model.gguf cases.bin out.bin
//
// cases.bin : uint32 n, then per case: uint32 len, bytes, uint8 flags
//             flags bit 0 = parse_special
// out.bin   : uint32 n, then per case: int32 n_ids, n_ids * int32 id,
//             int32 n_text, bytes (llama_detokenize of those ids)
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static bool read_u32(FILE * f, uint32_t & v) {
    return fread(&v, sizeof(v), 1, f) == 1;
}

static bool read_u8(FILE * f, uint8_t & v) {
    return fread(&v, sizeof(v), 1, f) == 1;
}

static bool write_u32(FILE * f, uint32_t v) {
    return fwrite(&v, sizeof(v), 1, f) == 1;
}

static bool write_i32(FILE * f, int32_t v) {
    return fwrite(&v, sizeof(v), 1, f) == 1;
}

static bool write_bytes(FILE * f, const char * data, size_t len) {
    return len == 0 || fwrite(data, 1, len, f) == len;
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s model.gguf cases.bin out.bin\n", argv[0]);
        return 2;
    }

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "FAIL: model load: %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    FILE * in = fopen(argv[2], "rb");
    if (!in) {
        fprintf(stderr, "FAIL: cases open: %s\n", argv[2]);
        return 1;
    }
    uint32_t n_cases = 0;
    if (!read_u32(in, n_cases)) {
        fprintf(stderr, "FAIL: cases header\n");
        return 1;
    }

    FILE * out = fopen(argv[3], "wb");
    if (!out) {
        fprintf(stderr, "FAIL: out open: %s\n", argv[3]);
        return 1;
    }
    if (!write_u32(out, n_cases)) {
        fprintf(stderr, "FAIL: out header\n");
        return 1;
    }

    for (uint32_t c = 0; c < n_cases; ++c) {
        uint32_t len = 0;
        if (!read_u32(in, len)) {
            fprintf(stderr, "FAIL: case %u truncated\n", c);
            return 1;
        }
        std::vector<char> text(len);
        if (len > 0 && fread(text.data(), 1, len, in) != len) {
            fprintf(stderr, "FAIL: case %u body truncated\n", c);
            return 1;
        }
        uint8_t flags = 0;
        if (!read_u8(in, flags)) {
            fprintf(stderr, "FAIL: case %u flags truncated\n", c);
            return 1;
        }
        const bool parse_special = (flags & 1) != 0;
        const char * text_ptr = len > 0 ? text.data() : "";

        std::vector<llama_token> ids(len + 16);
        int n_ids = llama_tokenize(vocab, text_ptr, (int32_t) len, ids.data(), (int32_t) ids.size(),
                                   /*add_special*/ false, parse_special);
        if (n_ids < 0) {
            ids.resize((size_t) -n_ids);
            n_ids = llama_tokenize(vocab, text_ptr, (int32_t) len, ids.data(), (int32_t) ids.size(),
                                   false, parse_special);
        }
        if (n_ids < 0) {
            fprintf(stderr, "FAIL: tokenize case %u (need %d)\n", c, n_ids);
            return 1;
        }
        ids.resize((size_t) n_ids);

        std::vector<char> decoded(len + 64);
        int n_text = llama_detokenize(vocab, ids.data(), (int32_t) ids.size(), decoded.data(),
                                      (int32_t) decoded.size(), /*remove_special*/ false,
                                      /*unparse_special*/ true);
        if (n_text < 0) {
            decoded.resize((size_t) -n_text);
            n_text = llama_detokenize(vocab, ids.data(), (int32_t) ids.size(), decoded.data(),
                                      (int32_t) decoded.size(), false, true);
        }
        if (n_text < 0) {
            fprintf(stderr, "FAIL: detokenize case %u (need %d)\n", c, n_text);
            return 1;
        }

        if (!write_i32(out, n_ids)) {
            fprintf(stderr, "FAIL: write ids count case %u\n", c);
            return 1;
        }
        for (int i = 0; i < n_ids; ++i) {
            if (!write_i32(out, ids[i])) {
                fprintf(stderr, "FAIL: write id case %u\n", c);
                return 1;
            }
        }
        if (!write_i32(out, n_text) || !write_bytes(out, decoded.data(), (size_t) n_text)) {
            fprintf(stderr, "FAIL: write text case %u\n", c);
            return 1;
        }
    }

    fclose(in);
    fclose(out);
    printf("n_vocab=%d n_cases=%u\n", n_vocab, n_cases);

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
