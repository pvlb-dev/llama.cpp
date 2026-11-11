#include "models.h"

#include "llama-memory-recurrent.h"

#include <cmath>
#include <cstdlib>
#include <utility>

//
// TARDITS - complex/hypercomplex language models (ml-lab/tardits)
//
// The GGUF stores complex tensors as split real/imag f32 planes. `tardits.arch`
// selects the family; this implementation covers `rat` at level 1 (recurrent
// fast-weight attention with a learned complex decay).
//
// Runtime state: llama_memory_recurrent, one row per sequence per layer.
// Layout inside a row: p*(hs*hs) + v*hs + k, where p < H is the real plane of
// head p and p >= H the imag plane of head p-H (see devops/research/m2-notes.md).
//
// Reference: devops/runtime.md, devops/gguf-bridge.md
//

void llama_model_tardits::load_arch_hparams(llama_model_loader & ml) {
    uint32_t level_ = 0;
    uint32_t hyper_dim_ = 0;
    ml.get_key("tardits.arch", arch_family, true);
    ml.get_key("tardits.level", level_, true);
    ml.get_key("tardits.hyper_dim", hyper_dim_, true);
    level     = (int32_t) level_;
    hyper_dim = (int32_t) hyper_dim_;

    GGML_ASSERT(level == 1 && "tardits: only level 1 is implemented so far");
    GGML_ASSERT(arch_family == "rat" && "tardits: only the rat family is implemented so far");
    GGML_ASSERT(hyper_dim == 1);

    // recurrent-state size, derived by n_embd_s() from the existing SSM fields:
    // 2 * n_head * head_size^2 * hyper_dim f32 per sequence per layer
    const uint32_t hs = hparams.n_embd / hparams.n_head();
    hparams.ssm_d_inner = hparams.n_head();
    hparams.ssm_d_state = 2 * hs * hs * (uint32_t) hyper_dim;
}

void llama_model_tardits::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hs = n_embd / n_head;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight.real"), {n_embd, n_vocab}, 0);
    tok_embd_im = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight.imag"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {2*n_embd, n_vocab}, 0);

    layers_tt.resize(n_layer);

    for (int i = 0; i < n_layer; ++i) {
        auto & L = layers_tt[i];

        L.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        L.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), {n_embd}, 0);

        // projections: complex weights and biases as two real planes each
        struct proj_refs {
            llm_tensor tensor;
            ggml_tensor ** w_re;
            ggml_tensor ** w_im;
            ggml_tensor ** b_re;
            ggml_tensor ** b_im;
        };
        const proj_refs projs[] = {
            { LLM_TENSOR_ATTN_Q,   &L.q_w_re,    &L.q_w_im,    &L.q_b_re,    &L.q_b_im    },
            { LLM_TENSOR_ATTN_K,   &L.k_w_re,    &L.k_w_im,    &L.k_b_re,    &L.k_b_im    },
            { LLM_TENSOR_ATTN_V,   &L.v_w_re,    &L.v_w_im,    &L.v_b_re,    &L.v_b_im    },
            { LLM_TENSOR_ATTN_OUT, &L.o_w_re,    &L.o_w_im,    &L.o_b_re,    &L.o_b_im    },
            { LLM_TENSOR_FFN_GATE, &L.gate_w_re, &L.gate_w_im, &L.gate_b_re, &L.gate_b_im },
            { LLM_TENSOR_FFN_UP,   &L.up_w_re,   &L.up_w_im,   &L.up_b_re,   &L.up_b_im   },
            { LLM_TENSOR_FFN_DOWN, &L.down_w_re, &L.down_w_im, &L.down_b_re, &L.down_b_im },
        };

        for (const auto & p : projs) {
            *p.w_re = create_tensor(tn(p.tensor, "weight.real", i), {n_embd, n_embd}, 0);
            *p.w_im = create_tensor(tn(p.tensor, "weight.imag", i), {n_embd, n_embd}, 0);
            *p.b_re = create_tensor(tn(p.tensor, "bias.real",   i), {n_embd}, 0);
            *p.b_im = create_tensor(tn(p.tensor, "bias.imag",   i), {n_embd}, 0);
        }

        if (arch_family == "rat") {
            L.gamma_re = create_tensor(tn(LLM_TENSOR_ATTN_GAMMA, "weight.real", i), {hs*hs, n_head}, 0);
            L.gamma_im = create_tensor(tn(LLM_TENSOR_ATTN_GAMMA, "weight.imag", i), {hs*hs, n_head}, 0);
        } else {
            L.rope_theta = create_tensor(tn(LLM_TENSOR_ROPE_THETA, "weight", i), {hs, n_head}, 0);
            L.rope_axis  = create_tensor(tn(LLM_TENSOR_ROPE_AXIS,  "weight", i), {hs, n_head}, 0);
        }
    }

    (void) ml;
}

std::unique_ptr<llm_graph_context> llama_model_tardits::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

//
// graph
//

llama_model_tardits::graph::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const auto & m = static_cast<const llama_model_tardits &>(model);

    const int64_t C       = hparams.n_embd;
    const int64_t H       = hparams.n_head();
    const int64_t hs      = C / H;
    const int64_t n_vocab = m.output->ne[1];
    const int64_t n_tok   = n_tokens;

    // single sequence for now: parity and llama-cli both run n_seq = 1
    GGML_ASSERT(ubatch.n_seqs == 1 && "tardits: single-sequence decode only for now");
    GGML_ASSERT(n_tok == (int64_t) ubatch.n_seq_tokens);

    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);
    GGML_ASSERT(mctx_cur != nullptr);

    const int32_t n_embd_s = (int32_t) hparams.n_embd_s();
    const int32_t head     = (int32_t) mctx_cur->get_head();

    using plane = std::pair<ggml_tensor *, ggml_tensor *>;

    // complex linear: y = W x + b, W = Wr + i Wi, x = xr + i xi
    auto cmul_lin = [&](const plane & x,
                        ggml_tensor * wr, ggml_tensor * wi,
                        ggml_tensor * br, ggml_tensor * bi) -> plane {
        ggml_tensor * yr = ggml_sub(ctx0, ggml_mul_mat(ctx0, wr, x.first),  ggml_mul_mat(ctx0, wi, x.second));
        ggml_tensor * yi = ggml_add(ctx0, ggml_mul_mat(ctx0, wi, x.first),  ggml_mul_mat(ctx0, wr, x.second));
        if (br) {
            yr = ggml_add(ctx0, yr, br);
            yi = ggml_add(ctx0, yi, bi);
        }
        return { yr, yi };
    };

    // HyperRMSNorm: normalizes amplitudes over the features, keeps phase.
    // stock rms_norm on the flattened 2C reals with weight/sqrt(2) and eps 5e-7
    auto hyper_rms_norm = [&](const plane & x, ggml_tensor * w) -> plane {
        ggml_tensor * flat = ggml_concat(ctx0, x.first, x.second, 0);          // [2C, T]
        ggml_tensor * w2   = ggml_concat(ctx0, w, w, 0);                       // [2C]
        w2 = ggml_scale(ctx0, w2, 1.0f/std::sqrt(2.0f));
        ggml_tensor * y = ggml_rms_norm(ctx0, flat, 5e-7f);
        y = ggml_mul(ctx0, y, w2);

        const size_t nbytes_c = ggml_row_size(y->type, C);
        ggml_tensor * yr = ggml_view_2d(ctx0, y, C, y->ne[1], y->nb[1], 0);
        ggml_tensor * yi = ggml_view_2d(ctx0, y, C, y->ne[1], y->nb[1], nbytes_c);
        return { yr, yi };
    };

    // embeddings for all tokens
    plane x = {
        build_inp_embd(m.tok_embd),
        ggml_get_rows(ctx0, m.tok_embd_im, res->get_inp_tokens()),
    };

    auto inp_out_ids = build_inp_out_ids();
    llm_graph_input_rs * inp_rs = build_rs_inp();

    for (int il = 0; il < n_layer; ++il) {
        const auto & L = m.layers_tt[il];

        const plane q = cmul_lin(x, L.q_w_re, L.q_w_im, L.q_b_re, L.q_b_im);
        const plane k = cmul_lin(x, L.k_w_re, L.k_w_im, L.k_b_re, L.k_b_im);
        const plane v = cmul_lin(x, L.v_w_re, L.v_w_im, L.v_b_re, L.v_b_im);

        // kv = v (x) conj(k) as a batched outer product (reduction length 1)
        ggml_tensor * kA_r = ggml_reshape_4d(ctx0, k.first,  1, hs, H, n_tok);
        ggml_tensor * kA_i = ggml_reshape_4d(ctx0, k.second, 1, hs, H, n_tok);
        ggml_tensor * vB_r = ggml_reshape_4d(ctx0, v.first,  1, hs, H, n_tok);
        ggml_tensor * vB_i = ggml_reshape_4d(ctx0, v.second, 1, hs, H, n_tok);

        ggml_tensor * kv_r = ggml_add(ctx0,
                ggml_mul_mat(ctx0, kA_r, vB_r), ggml_mul_mat(ctx0, kA_i, vB_i));   // {hs,hs,H,T}
        ggml_tensor * kv_i = ggml_sub(ctx0,
                ggml_mul_mat(ctx0, kA_r, vB_i), ggml_mul_mat(ctx0, kA_i, vB_r));

        // state read (gather copy of the previous state for this layer)
        ggml_tensor * s_l = mctx_cur->get_s_l(il);
        ggml_tensor * st  = build_rs(inp_rs, s_l, n_embd_s, 1);                   // {n_embd_s, 1}

        ggml_tensor * gr = ggml_reshape_3d(ctx0, L.gamma_re, hs, hs, H);
        ggml_tensor * gi = ggml_reshape_3d(ctx0, L.gamma_im, hs, hs, H);

        ggml_tensor * q3_r = ggml_reshape_3d(ctx0, q.first,  hs, H, n_tok);
        ggml_tensor * q3_i = ggml_reshape_3d(ctx0, q.second, hs, H, n_tok);

        // one fused op: recurrence + recall for the whole token block
        ggml_tensor * scan = ggml_tardits_scan(ctx0, kv_r, kv_i, q3_r, q3_i, gr, gi, st);

        ggml_tensor * o_r = ggml_view_2d(ctx0, scan, C, n_tok, scan->nb[1], 0);
        ggml_tensor * o_i = ggml_view_2d(ctx0, scan, C, n_tok, scan->nb[1], (size_t) n_tok * C * ggml_element_size(scan));

        // note: ggml_tardits_scan already applies 1/sqrt(2^level * head_size)

        const plane o = cmul_lin({o_r, o_i}, L.o_w_re, L.o_w_im, L.o_b_re, L.o_b_im);

        // branch norm: x = x + norm(sublayer(x))
        const plane o_n = hyper_rms_norm(o, L.attn_norm);
        x = { ggml_add(ctx0, x.first, o_n.first), ggml_add(ctx0, x.second, o_n.second) };

        // SAIL: w3(cd_mul(w1(x), w2(x)))
        const plane a = cmul_lin(x, L.gate_w_re, L.gate_w_im, L.gate_b_re, L.gate_b_im);
        const plane b = cmul_lin(x, L.up_w_re,   L.up_w_im,   L.up_b_re,   L.up_b_im);

        const plane p = {
            ggml_sub(ctx0, ggml_mul(ctx0, a.first, b.first), ggml_mul(ctx0, a.second, b.second)),
            ggml_add(ctx0, ggml_mul(ctx0, a.first, b.second), ggml_mul(ctx0, a.second, b.first)),
        };

        const plane f = cmul_lin(p, L.down_w_re, L.down_w_im, L.down_b_re, L.down_b_im);
        const plane f_n = hyper_rms_norm(f, L.ffn_norm);
        x = { ggml_add(ctx0, x.first, f_n.first), ggml_add(ctx0, x.second, f_n.second) };

        // write the new state back (after the old state has been consumed)
        ggml_tensor * s_new = ggml_view_1d(ctx0, scan, n_embd_s,
                2 * (size_t) n_tok * C * ggml_element_size(scan));
        ggml_tensor * dst = ggml_view_2d(ctx0, s_l, n_embd_s, 1, s_l->nb[1], (size_t) head * s_l->nb[1]);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, s_new, dst));
    }

    const plane x_n = hyper_rms_norm(x, m.output_norm);

    // output.weight is plane-major: [all real C rows, all imag C rows]
    const size_t nbytes_c = ggml_element_size(m.output) * C;
    ggml_tensor * w_re = ggml_view_2d(ctx0, m.output, C, n_vocab, m.output->nb[1], 0);
    ggml_tensor * w_im = ggml_view_2d(ctx0, m.output, C, n_vocab, m.output->nb[1], nbytes_c);

    ggml_tensor * logits = ggml_add(ctx0,
            ggml_mul_mat(ctx0, w_re, x_n.first),
            ggml_mul_mat(ctx0, w_im, x_n.second));

    if (inp_out_ids) {
        logits = ggml_get_rows(ctx0, logits, inp_out_ids);
    }

    cb(logits, "result_output", -1);

    res->t_logits = logits;
    res->t_embd   = logits;
}
