#include "models.h"

#include <cmath>
#include <cstdlib>
#include <utility>

//
// TARDITS - complex/hypercomplex language models (ml-lab/tardits)
//
// The GGUF stores complex tensors as split real/imag f32 planes. `tardits.arch`
// selects the family; this first implementation covers `rat` at level 1 (and the
// loader for `hyper`), decoded one token at a time (M2a).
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

    // standard keys (context_length, embedding_length, block_count, head_count) are
    // already loaded by the base loader; this arch has no rope and no ffn hparams
    GGML_ASSERT(level == 1 && "tardits: only level 1 is implemented so far");
    GGML_ASSERT(arch_family == "rat" && "tardits: only the rat family is implemented so far");
    GGML_ASSERT(hyper_dim == 1);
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
            *p.w_re  = create_tensor(tn(p.tensor, "weight.real", i), {n_embd, n_embd}, 0);
            *p.w_im  = create_tensor(tn(p.tensor, "weight.imag", i), {n_embd, n_embd}, 0);
            *p.b_re  = create_tensor(tn(p.tensor, "bias.real",   i), {n_embd}, 0);
            *p.b_im  = create_tensor(tn(p.tensor, "bias.imag",   i), {n_embd}, 0);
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

    const int64_t n_embd_ = hparams.n_embd;
    const int64_t n_head_ = hparams.n_head();
    const int64_t hs      = n_embd_ / n_head_;
    const int64_t n_vocab = m.output->ne[1];
    const int64_t C       = n_embd_;

    // M2a: one token at a time, zero initial state. The recurrent state lands in M2b.
    GGML_ASSERT(n_tokens == 1 && "tardits: only single-token decode is implemented so far");

    using plane = std::pair<ggml_tensor *, ggml_tensor *>;

    // complex linear: y = W x + b, W = Wr + i Wi, x = xr + i xi
    auto cmul_lin = [&](ggml_tensor * xr, ggml_tensor * xi,
                        ggml_tensor * wr, ggml_tensor * wi,
                        ggml_tensor * br, ggml_tensor * bi) -> plane {
        ggml_tensor * yr = ggml_sub(ctx0, ggml_mul_mat(ctx0, wr, xr), ggml_mul_mat(ctx0, wi, xi));
        ggml_tensor * yi = ggml_add(ctx0, ggml_mul_mat(ctx0, wi, xr), ggml_mul_mat(ctx0, wr, xi));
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

    // complex (RAT) block: q/k/v -> v (x) conj(k) -> state decay -> recall -> out_proj
    // state is zero for the first token, so out = (v (x) conj(k)) @ q
    auto rat_block = [&](const plane & x, const llama_model_tardits::layer & L) -> plane {
        const plane q = cmul_lin(x.first, x.second, L.q_w_re, L.q_w_im, L.q_b_re, L.q_b_im);
        const plane k = cmul_lin(x.first, x.second, L.k_w_re, L.k_w_im, L.k_b_re, L.k_b_im);
        const plane v = cmul_lin(x.first, x.second, L.v_w_re, L.v_w_im, L.v_b_re, L.v_b_im);

        // kv = v (x) conj(k), per head: rank-1 outer product done as a
        // reduction-length-1 matmul so the result is [k, v, H] directly
        auto as_k = [&](ggml_tensor * t) { return ggml_reshape_3d(ctx0, t, 1, hs, n_head_); };
        auto as_v = [&](ggml_tensor * t) { return ggml_reshape_3d(ctx0, t, 1, hs, n_head_); };

        const ggml_tensor * k_r = as_k(k.first);
        const ggml_tensor * k_i = as_k(k.second);
        const ggml_tensor * v_r = as_v(v.first);
        const ggml_tensor * v_i = as_v(v.second);

        ggml_tensor * kv_r = ggml_add(ctx0,
                ggml_mul_mat(ctx0, (ggml_tensor *) k_r, (ggml_tensor *) v_r),
                ggml_mul_mat(ctx0, (ggml_tensor *) k_i, (ggml_tensor *) v_i));
        ggml_tensor * kv_i = ggml_sub(ctx0,
                ggml_mul_mat(ctx0, (ggml_tensor *) k_i, (ggml_tensor *) v_r),
                ggml_mul_mat(ctx0, (ggml_tensor *) k_r, (ggml_tensor *) v_i));

        ggml_tensor * o_r = nullptr;
        ggml_tensor * o_i = nullptr;

        // M2a: zero initial state, so recall collapses to
        //   out = v * sum_k conj(k_k) q_k
        // The general state path (outer product + decay + recall) is built under
        // TARDITS_USE_STATE and lands in M2b.
        if (!getenv("TARDITS_USE_STATE")) {
            ggml_tensor * q_r = ggml_reshape_3d(ctx0, q.first,  hs, 1, n_head_);
            ggml_tensor * q_i = ggml_reshape_3d(ctx0, q.second, hs, 1, n_head_);
            ggml_tensor * kf_r = ggml_reshape_3d(ctx0, k.first,  hs, 1, n_head_);
            ggml_tensor * kf_i = ggml_reshape_3d(ctx0, k.second, hs, 1, n_head_);
            ggml_tensor * s_r = ggml_add(ctx0,
                    ggml_mul_mat(ctx0, kf_r, q_r),
                    ggml_mul_mat(ctx0, kf_i, q_i));
            ggml_tensor * s_i = ggml_sub(ctx0,
                    ggml_mul_mat(ctx0, kf_r, q_i),
                    ggml_mul_mat(ctx0, kf_i, q_r));
            ggml_tensor * v_r3 = ggml_reshape_3d(ctx0, v.first,  hs, 1, n_head_);
            ggml_tensor * v_i3 = ggml_reshape_3d(ctx0, v.second, hs, 1, n_head_);
            o_r = ggml_sub(ctx0,
                    ggml_mul(ctx0, v_r3, s_r),
                    ggml_mul(ctx0, v_i3, s_i));
            o_i = ggml_add(ctx0,
                    ggml_mul(ctx0, v_r3, s_i),
                    ggml_mul(ctx0, v_i3, s_r));
        } else {
            // recall out[v] = sum_k S[k,v] * q[k]  (S == kv for the first token)
            ggml_tensor * q3r = ggml_reshape_3d(ctx0, q.first,  hs, 1, n_head_);
            ggml_tensor * q3i = ggml_reshape_3d(ctx0, q.second, hs, 1, n_head_);

            o_r = ggml_sub(ctx0,
                    ggml_mul_mat(ctx0, kv_r, q3r),
                    ggml_mul_mat(ctx0, kv_i, q3i));
            o_i = ggml_add(ctx0,
                    ggml_mul_mat(ctx0, kv_r, q3i),
                    ggml_mul_mat(ctx0, kv_i, q3r));
        }

        const float scale = 1.0f/std::sqrt(float(hs * 2)); // 1/sqrt(2^level * head_size)
        o_r = ggml_scale(ctx0, ggml_reshape_2d(ctx0, o_r, C, 1), scale);
        o_i = ggml_scale(ctx0, ggml_reshape_2d(ctx0, o_i, C, 1), scale);

        return cmul_lin(o_r, o_i, L.o_w_re, L.o_w_im, L.o_b_re, L.o_b_im);
    };

    // SAIL: w3(cd_mul(w1(x), w2(x))) - the hypercomplex product is the nonlinearity
    auto sail_block = [&](const plane & x, const llama_model_tardits::layer & L) -> plane {
        const plane a = cmul_lin(x.first, x.second, L.gate_w_re, L.gate_w_im, L.gate_b_re, L.gate_b_im);
        const plane b = cmul_lin(x.first, x.second, L.up_w_re,   L.up_w_im,   L.up_b_re,   L.up_b_im);

        ggml_tensor * p_r = ggml_sub(ctx0, ggml_mul(ctx0, a.first, b.first), ggml_mul(ctx0, a.second, b.second));
        ggml_tensor * p_i = ggml_add(ctx0, ggml_mul(ctx0, a.first, b.second), ggml_mul(ctx0, a.second, b.first));

        return cmul_lin(p_r, p_i, L.down_w_re, L.down_w_im, L.down_b_re, L.down_b_im);
    };

    // input embeddings: two planes
    plane x = { build_inp_embd(m.tok_embd), nullptr };
    x.second = ggml_get_rows(ctx0, m.tok_embd_im, res->get_inp_tokens());

    const char * stage_env = getenv("TARDITS_STAGE");
    const int  stage_max = stage_env ? atoi(stage_env) : (int) n_layer;
    for (int il = 0; il < std::min<int>(n_layer, stage_max); ++il) {
        const auto & L = m.layers_tt[il];

        const bool skip_sail = getenv("TARDITS_SKIP_SAIL") != nullptr;
        const bool skip_attn = getenv("TARDITS_SKIP_ATTN") != nullptr;

        // branch norm: x = x + norm(sublayer(x))
        if (!skip_attn) {
            const plane sa = rat_block(x, L);
            const plane sa_n = hyper_rms_norm(sa, L.attn_norm);
            x = { ggml_add(ctx0, x.first, sa_n.first), ggml_add(ctx0, x.second, sa_n.second) };
        }

        if (!skip_sail) {
            const plane ff = sail_block(x, L);
            const plane ff_n = hyper_rms_norm(ff, L.ffn_norm);
            x = { ggml_add(ctx0, x.first, ff_n.first), ggml_add(ctx0, x.second, ff_n.second) };
        }
    }

    const plane x_n = hyper_rms_norm(x, m.output_norm);

    // output.weight is plane-major: [all real C rows, all imag C rows]
    const size_t nbytes_c = ggml_element_size(m.output) * C;
    ggml_tensor * w_re = ggml_view_2d(ctx0, m.output, C, n_vocab, m.output->nb[1], 0);
    ggml_tensor * w_im = ggml_view_2d(ctx0, m.output, C, n_vocab, m.output->nb[1], nbytes_c);

    ggml_tensor * logits = ggml_add(ctx0,
            ggml_mul_mat(ctx0, w_re, x_n.first),
            ggml_mul_mat(ctx0, w_im, x_n.second));

    cb(logits, "result_output", -1);
    res->t_logits = logits;
    res->t_embd   = x_n.first;
}
