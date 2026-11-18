#include "models.h"

#include "llama-memory-recurrent.h"

#include <cmath>
#include <utility>

// minimal token-id graph input for the level >= 2 path (embeddings are n*C wide,
// so the generic build_inp_embd cannot be used)
struct llm_graph_input_tt_tokens : public llm_graph_input_i {
    ggml_tensor * tokens = nullptr;

    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(ubatch->token);
        ggml_backend_tensor_set(tokens, ubatch->token, 0,
                (size_t) ggml_nelements(tokens)*sizeof(llama_token));
    }
};

//
// TARDITS - complex/hypercomplex language models (ml-lab/tardits)
//
// One GGUF arch string, family selected by `tardits.arch`:
//   - rat   : recurrent fast-weight attention; layer layers are recurrent state
//   - hyper : complex-valued attention (GyRoPE, real-part Hermitian attention, SAIL)
//
// Complex tensors are stored as split real/imag f32 planes. The arch is declared
// hybrid so one file can mix attention and recurrent layers; for the shipped
// families the layers are uniform (rat = all recurrent, hyper = all attention).
//
// Reference: AGENTS.d/runtime.md, AGENTS.d/gguf-bridge.md, AGENTS.d/research/m2-notes.md
//

void llama_model_tardits::load_arch_hparams(llama_model_loader & ml) {
    uint32_t level_ = 0;
    uint32_t hyper_dim_ = 0;
    ml.get_key("tardits.arch", arch_family, true);
    ml.get_key("tardits.level", level_, true);
    ml.get_key("tardits.hyper_dim", hyper_dim_, true);
    level     = (int32_t) level_;
    hyper_dim = (int32_t) hyper_dim_;

    GGML_ASSERT(level >= 1 && level <= 7); // 128 real dims
    GGML_ASSERT(arch_family == "rat" || arch_family == "hyper");
    GGML_ASSERT(hyper_dim == (1 << (level - 1)));

    // tesseract / WereRAT: teacher-borrowed embedding+head behind a real bridge
    std::string bridge_kind;
    if (ml.get_key("tardits.bridge", bridge_kind, false)) {
        GGML_ASSERT(bridge_kind == "real" && "tesseract: only the real bridge is supported");
        hijack = true;
        uint32_t td = 0;
        ml.get_key("tardits.teacher_d", td, true);
        teacher_d = (int32_t) td;
        ml.get_key("tardits.head_norm", head_norm, false);
        ml.get_key("tardits.teacher_norm_eps", teacher_norm_eps, false);
        GGML_ASSERT(level == 1 && arch_family == "rat");
        GGML_ASSERT(teacher_d > 0);
    }

    const uint32_t hs = hparams.n_embd / hparams.n_head();
    const uint32_t n  = 1u << level;

    // per-layer memory selection (bulk-filled before this hook from llm_arch_is_hybrid)
    const uint32_t is_recr = arch_family == "rat" ? 1 : 0;
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = is_recr;
    }

    if (arch_family == "hyper") {
        // attention runs over the flattened hypercomplex channels: n*hs reals per head
        hparams.n_embd_head_k_full = n * hs;
        hparams.n_embd_head_v_full = n * hs;
        hparams.n_rot_full         = n * hs;
    }

    // recurrent-state size, derived by n_embd_s() from the existing SSM fields:
    // 2 * n_head * head_size^2 * hyper_dim f32 per sequence per layer
    hparams.ssm_d_inner = hparams.n_head();
    hparams.ssm_d_state = 2 * hs * hs * (uint32_t) hyper_dim;
}

void llama_model_tardits::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hs = n_embd / n_head;
    const int64_t n  = 1ll << level;
    const bool is_rat = arch_family == "rat";
    const bool hc     = level >= 2;

    if (hijack) {
        // tesseract / WereRAT: frozen teacher E + real bridge around a level-1 complex RAT trunk
        hijack_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {teacher_d, n_vocab}, 0);
        bridge_in_w = create_tensor(tn(LLM_TENSOR_BRIDGE_IN,  "weight"), {teacher_d, 2*n_embd}, 0);
        bridge_in_b = create_tensor(tn(LLM_TENSOR_BRIDGE_IN,  "bias"),   {2*n_embd}, 0);
        bridge_out_w = create_tensor(tn(LLM_TENSOR_BRIDGE_OUT, "weight"), {2*n_embd, teacher_d}, 0);
        if (head_norm) {
            bridge_norm_w = create_tensor(tn(LLM_TENSOR_BRIDGE_OUT, "norm"), {teacher_d}, 0);
        }
        output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);

        layers_tt.resize(n_layer);
        for (int i = 0; i < n_layer; ++i) {
            auto & L = layers_tt[i];
            L.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
            L.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), {n_embd}, 0);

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
            L.gamma_re = create_tensor(tn(LLM_TENSOR_ATTN_GAMMA, "weight.real", i), {hs*hs, n_head}, 0);
            L.gamma_im = create_tensor(tn(LLM_TENSOR_ATTN_GAMMA, "weight.imag", i), {hs*hs, n_head}, 0);
        }
        (void) ml;
        return;
    }

    if (hc) {
        // level >= 2: single real tensors, hypercomplex components interleaved per channel,
        // every hypercomplex linear pre-spread into a real matrix at conversion time
        tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n*n_embd, n_vocab}, 0);
        output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
        output      = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {n*n_embd, n_vocab}, 0);

        layers_tt.resize(n_layer);
        for (int i = 0; i < n_layer; ++i) {
            auto & L = layers_tt[i];
            L.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
            L.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), {n_embd}, 0);

            struct refs_t { llm_tensor t; ggml_tensor ** w; ggml_tensor ** b; };
            const refs_t refs[] = {
                { LLM_TENSOR_ATTN_Q,   &L.q_w_re,    &L.q_b_re    },
                { LLM_TENSOR_ATTN_K,   &L.k_w_re,    &L.k_b_re    },
                { LLM_TENSOR_ATTN_V,   &L.v_w_re,    &L.v_b_re    },
                { LLM_TENSOR_ATTN_OUT, &L.o_w_re,    &L.o_b_re    },
                { LLM_TENSOR_FFN_GATE, &L.gate_w_re, &L.gate_b_re },
                { LLM_TENSOR_FFN_UP,   &L.up_w_re,   &L.up_b_re   },
                { LLM_TENSOR_FFN_DOWN, &L.down_w_re, &L.down_b_re },
            };
            for (const auto & r : refs) {
                *r.w = create_tensor(tn(r.t, "weight", i), {n*n_embd, n*n_embd}, 0);
                *r.b = create_tensor(tn(r.t, "bias",   i), {n*n_embd}, 0);
            }

            if (is_rat) {
                // gamma: [n, hs_v, hs_k, H], interleaved hypercomplex per (v,k) pair
                L.gamma_re = create_tensor(tn(LLM_TENSOR_ATTN_GAMMA, "weight", i), {n, hs, hs, n_head}, 0);
            } else {
                L.rope_theta = create_tensor(tn(LLM_TENSOR_ROPE_THETA, "weight", i), {hs, n_head}, 0);
                L.rope_axis  = create_tensor(tn(LLM_TENSOR_ROPE_AXIS,  "weight", i), {n - 1, hs, n_head}, 0);
            }
        }
        (void) ml;
        return;
    }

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
            // hyper: the attention output projection is folded into one real matrix
            // and applied inside build_attn (see tardits2gguf/convert.py:spread_out_proj)
            if (!is_rat && p.tensor == LLM_TENSOR_ATTN_OUT) {
                continue;
            }
            *p.w_re = create_tensor(tn(p.tensor, "weight.real", i), {n_embd, n_embd}, 0);
            *p.w_im = create_tensor(tn(p.tensor, "weight.imag", i), {n_embd, n_embd}, 0);
            *p.b_re = create_tensor(tn(p.tensor, "bias.real",   i), {n_embd}, 0);
            *p.b_im = create_tensor(tn(p.tensor, "bias.imag",   i), {n_embd}, 0);
        }

        if (is_rat) {
            L.gamma_re = create_tensor(tn(LLM_TENSOR_ATTN_GAMMA, "weight.real", i), {hs*hs, n_head}, 0);
            L.gamma_im = create_tensor(tn(LLM_TENSOR_ATTN_GAMMA, "weight.imag", i), {hs*hs, n_head}, 0);
        } else {
            L.out_proj_w = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {2*n_embd, 2*n_embd}, 0);
            L.out_proj_b = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "bias",   i), {2*n_embd}, 0);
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
    const int64_t n_vocab = m.hijack ? m.hijack_embd->ne[1] : m.output->ne[1];
    const int64_t n_tok   = n_tokens;

    const bool hijack  = m.hijack;
    const bool is_rat  = model.arch == LLM_ARCH_TARDITS || model.arch == LLM_ARCH_TESSERACT;

    // the recurrent path handles one sequence per graph for now
    if (is_rat) {
        GGML_ASSERT(ubatch.n_seqs == 1 && "tardits: single-sequence decode only for now");
        GGML_ASSERT(n_tok == (int64_t) ubatch.n_seq_tokens);
    }

    // uniform families use separate arch strings, so the memory type is fixed:
    // tardits = recurrent, tardits-hyper = plain attention/KV cache
    const auto * mctx_recr = is_rat
        ? static_cast<const llama_memory_recurrent_context *>(mctx)
        : nullptr;
    if (is_rat) {
        GGML_ASSERT(mctx_recr != nullptr);
    }

    const int32_t n_embd_s = (int32_t) hparams.n_embd_s();

    const int level = (int) m.level;
    const bool hc   = level >= 2;

    if (hc) {
        // ---- level >= 2: one real tensor per activation ------------------------
        // layout: n hypercomplex components interleaved per channel
        const int64_t n  = 1ll << level;
        const int64_t hd = n / 2;
        const int64_t F  = C * n;                                   // flattened channel size
        (void) hd;

        auto inp_tok = std::make_unique<llm_graph_input_tt_tokens>();
        inp_tok->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tok);
        ggml_set_input(inp_tok->tokens);
        ggml_tensor * tok_ids = inp_tok->tokens;
        res->add_input(std::move(inp_tok));

        ggml_tensor * x_flat = ggml_get_rows(ctx0, m.tok_embd, tok_ids);   // {F, T}
        auto inp_out_ids = build_inp_out_ids();

        auto lin = [&](ggml_tensor * w, ggml_tensor * b, ggml_tensor * inp) -> ggml_tensor * {
            return ggml_add(ctx0, ggml_mul_mat(ctx0, w, inp), b);
        };

        // HyperRMSNorm on the flattened n*C reals: weight repeated n times, /sqrt(2), eps 5e-7
        auto hnorm_hc = [&](ggml_tensor * flat, ggml_tensor * w) -> ggml_tensor * {
            ggml_tensor * shp = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n, C, 1);
            ggml_tensor * we  = ggml_repeat(ctx0, ggml_reshape_3d(ctx0, w, 1, C, 1), shp);
            we = ggml_reshape_2d(ctx0, we, F, 1);
            we = ggml_scale(ctx0, we, 1.0f/std::sqrt(2.0f));
            ggml_tensor * y = ggml_rms_norm(ctx0, flat, 5e-7f);
            return ggml_mul(ctx0, y, we);
        };

        if (is_rat) {
            // ---- RAT level >= 2: fused hypercomplex fast-weight scan -----------
            llm_graph_input_rs * inp_rs = build_rs_inp();
            for (int il = 0; il < n_layer; ++il) {
                const auto & L = m.layers_tt[il];

                ggml_tensor * q = lin(L.q_w_re, L.q_b_re, x_flat);   // {F,T}
                ggml_tensor * k = lin(L.k_w_re, L.k_b_re, x_flat);
                ggml_tensor * v = lin(L.v_w_re, L.v_b_re, x_flat);

                ggml_tensor * q4 = ggml_reshape_4d(ctx0, q, n, hs, H, n_tok);
                ggml_tensor * k4 = ggml_reshape_4d(ctx0, k, n, hs, H, n_tok);
                ggml_tensor * v4 = ggml_reshape_4d(ctx0, v, n, hs, H, n_tok);

                ggml_tensor * s_l = mctx_recr->get_s_l(il);
                ggml_tensor * st  = build_rs(inp_rs, s_l, n_embd_s, 1);        // {n_embd_s, 1}

                // one node: decay + ingest + recall for the whole token block
                ggml_tensor * scan = ggml_tardits_scan_cd(ctx0, v4, k4, q4, L.gamma_re, st, level);

                ggml_tensor * out_flat = ggml_view_2d(ctx0, scan, F, n_tok, F*4, 0);
                ggml_tensor * o   = lin(L.o_w_re, L.o_b_re, out_flat);
                ggml_tensor * o_n = hnorm_hc(o, L.attn_norm);
                x_flat = ggml_add(ctx0, x_flat, o_n);

                // write the new state back (after the old state has been consumed)
                ggml_tensor * s_new = ggml_view_2d(ctx0, scan, n_embd_s, 1,
                        (size_t) n_embd_s*4, (size_t) F*n_tok*4);
                const int32_t head = (int32_t) mctx_recr->get_head();
                ggml_tensor * dst = ggml_view_2d(ctx0, s_l, n_embd_s, 1, s_l->nb[1],
                        (size_t) head * s_l->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, s_new, dst));

                // SAIL: w3(cd_mul(w1(x), w2(x)))
                ggml_tensor * a = ggml_reshape_3d(ctx0, lin(L.gate_w_re, L.gate_b_re, x_flat), n, C, n_tok);
                ggml_tensor * b = ggml_reshape_3d(ctx0, lin(L.up_w_re,   L.up_b_re,   x_flat), n, C, n_tok);
                ggml_tensor * p = ggml_cd_mul(ctx0, a, b, level);
                ggml_tensor * f   = lin(L.down_w_re, L.down_b_re, ggml_reshape_2d(ctx0, p, F, n_tok));
                ggml_tensor * f_n = hnorm_hc(f, L.ffn_norm);
                x_flat = ggml_add(ctx0, x_flat, f_n);
            }
        } else {
            // ---- HyperFormer level >= 2: GyRoPE + real-channel attention --------
            llm_graph_input_attn_kv * inp_attn = build_attn_inp_kv();
            ggml_tensor * inp_pos = build_inp_pos();

            // GyRoPE rotor in interleaved order: [cos(phi), sin(phi)*u_0, ...]
            auto gyrope = [&](ggml_tensor * flat, const llama_model_tardits::layer & L) -> ggml_tensor * {
                ggml_tensor * pos = ggml_cast(ctx0, inp_pos, GGML_TYPE_F32);
                pos = ggml_reshape_3d(ctx0, pos, 1, 1, n_tok);

                ggml_tensor * th3 = ggml_reshape_3d(ctx0, L.rope_theta, hs, H, 1);
                ggml_tensor * shp2 = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, hs, H, n_tok);
                ggml_tensor * phi = ggml_mul(ctx0,
                        ggml_repeat(ctx0, th3, shp2),
                        ggml_repeat(ctx0, pos, shp2));                    // {hs,H,T}
                ggml_tensor * c = ggml_cos(ctx0, phi);
                ggml_tensor * s = ggml_sin(ctx0, phi);

                ggml_tensor * shp3 = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n - 1, hs, H, n_tok);
                ggml_tensor * si   = ggml_repeat(ctx0, ggml_reshape_4d(ctx0, s, 1, hs, H, n_tok), shp3);
                ggml_tensor * u    = ggml_reshape_4d(ctx0, L.rope_axis, n - 1, hs, H, 1);
                ggml_tensor * sinus = ggml_mul(ctx0, si, u);               // {n-1,hs,H,T}

                ggml_tensor * rotor = ggml_concat(ctx0,
                        ggml_reshape_4d(ctx0, c, 1, hs, H, n_tok), sinus, 0);   // {n,hs,H,T}
                rotor = ggml_reshape_3d(ctx0, rotor, n, C, n_tok);

                ggml_tensor * q3 = ggml_reshape_3d(ctx0, flat, n, C, n_tok);
                return ggml_cd_mul(ctx0, q3, rotor, level);                // {n,C,T}
            };

            for (int il = 0; il < n_layer; ++il) {
                const auto & L = m.layers_tt[il];

                ggml_tensor * q = lin(L.q_w_re, L.q_b_re, x_flat);
                ggml_tensor * k = lin(L.k_w_re, L.k_b_re, x_flat);
                ggml_tensor * v = lin(L.v_w_re, L.v_b_re, x_flat);

                ggml_tensor * qg = gyrope(q, L);                           // {n,C,T}
                ggml_tensor * kg = gyrope(k, L);

                // attention over n*hs real channels per head
                ggml_tensor * qf = ggml_reshape_3d(ctx0, qg, n*hs, H, n_tok);
                ggml_tensor * kf = ggml_reshape_3d(ctx0, kg, n*hs, H, n_tok);
                ggml_tensor * vf = ggml_reshape_3d(ctx0, v,  n*hs, H, n_tok);

                ggml_tensor * attn = build_attn(inp_attn, nullptr, nullptr, nullptr,
                        qf, kf, vf, nullptr, nullptr, nullptr, 1.0f/std::sqrt(float(n*hs)), il); // {F,T}
                ggml_tensor * o = lin(L.o_w_re, L.o_b_re, attn);
                ggml_tensor * o_n = hnorm_hc(o, L.attn_norm);
                x_flat = ggml_add(ctx0, x_flat, o_n);

                // SAIL: w3(cd_mul(w1(x), w2(x)))
                ggml_tensor * a = ggml_reshape_3d(ctx0, lin(L.gate_w_re, L.gate_b_re, x_flat), n, C, n_tok);
                ggml_tensor * b = ggml_reshape_3d(ctx0, lin(L.up_w_re,   L.up_b_re,   x_flat), n, C, n_tok);
                ggml_tensor * p = ggml_cd_mul(ctx0, a, b, level);           // {n,C,T}
                ggml_tensor * f = lin(L.down_w_re, L.down_b_re, ggml_reshape_2d(ctx0, p, F, n_tok));
                ggml_tensor * f_n = hnorm_hc(f, L.ffn_norm);
                x_flat = ggml_add(ctx0, x_flat, f_n);
            }
        }

        ggml_tensor * x_n = hnorm_hc(x_flat, m.output_norm);
        ggml_tensor * logits = ggml_mul_mat(ctx0, m.output, x_n);      // {V,T}
        if (inp_out_ids) {
            logits = ggml_get_rows(ctx0, logits, inp_out_ids);
        }
        cb(logits, "result_output", -1);
        res->t_logits = logits;
        res->t_embd   = logits;
        return;
    }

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
    plane x;
    if (hijack) {
        // ids -> frozen teacher E -> real bridge -> deinterleaved {real, imag} complex planes
        auto inp_tok = std::make_unique<llm_graph_input_tt_tokens>();
        inp_tok->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tok);
        ggml_set_input(inp_tok->tokens);
        ggml_tensor * tok_ids = inp_tok->tokens;
        res->add_input(std::move(inp_tok));

        ggml_tensor * emb = ggml_get_rows(ctx0, m.hijack_embd, tok_ids);       // {teacher_d, T}
        ggml_tensor * lat = ggml_add(ctx0,
                ggml_mul_mat(ctx0, m.bridge_in_w, emb),                        // {2C, T}
                m.bridge_in_b);
        const size_t ts = ggml_element_size(lat);
        ggml_tensor * re3 = ggml_view_3d(ctx0, lat, 1, C, n_tok, 2*ts, 2*C*ts, 0);
        ggml_tensor * im3 = ggml_view_3d(ctx0, lat, 1, C, n_tok, 2*ts, 2*C*ts, ts);
        x = { ggml_reshape_2d(ctx0, ggml_cont(ctx0, re3), C, n_tok),
              ggml_reshape_2d(ctx0, ggml_cont(ctx0, im3), C, n_tok) };
    } else {
        x = {
            build_inp_embd(m.tok_embd),
            ggml_get_rows(ctx0, m.tok_embd_im, res->get_inp_tokens()),
        };
    }

    llm_graph_input_rs       * inp_rs   = is_rat ? build_rs_inp() : nullptr;
    llm_graph_input_attn_kv  * inp_attn = is_rat ? nullptr : build_attn_inp_kv();

    auto inp_out_ids = build_inp_out_ids();
    ggml_tensor * inp_pos = is_rat ? nullptr : build_inp_pos();

    for (int il = 0; il < n_layer; ++il) {
        const auto & L = m.layers_tt[il];

        if (is_rat) {
            // ---- RAT: recurrent fast-weight attention -------------------------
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

            ggml_tensor * s_l = mctx_recr->get_s_l(il);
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

            // write the new state back (after the old state has been consumed)
            ggml_tensor * s_new = ggml_view_1d(ctx0, scan, n_embd_s,
                    2 * (size_t) n_tok * C * ggml_element_size(scan));
            const int32_t head = (int32_t) mctx_recr->get_head();
            ggml_tensor * dst = ggml_view_2d(ctx0, s_l, n_embd_s, 1, s_l->nb[1], (size_t) head * s_l->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, s_new, dst));
        } else {
            // ---- HyperFormer: complex attention --------------------------------
            const plane q = cmul_lin(x, L.q_w_re, L.q_w_im, L.q_b_re, L.q_b_im);
            const plane k = cmul_lin(x, L.k_w_re, L.k_w_im, L.k_b_re, L.k_b_im);
            const plane v = cmul_lin(x, L.v_w_re, L.v_w_im, L.v_b_re, L.v_b_im);

            // GyRoPE: rotor = (cos(theta*pos), sin(theta*pos)*u), identity at pos 0
            auto gyrope = [&](const plane & p) -> plane {
                ggml_tensor * th  = ggml_reshape_3d(ctx0, L.rope_theta, hs, H, 1);
                ggml_tensor * ax  = ggml_reshape_3d(ctx0, L.rope_axis,  hs, H, 1);
                ggml_tensor * pos = ggml_cast(ctx0, inp_pos, GGML_TYPE_F32);            // {T}
                pos = ggml_reshape_3d(ctx0, pos, 1, 1, n_tok);
                // phi = theta * pos broadcast over heads and tokens
                ggml_tensor * shp     = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, hs, H, n_tok);
                ggml_tensor * th_rep  = ggml_repeat(ctx0, th,  shp);
                ggml_tensor * pos_rep = ggml_repeat(ctx0, pos, shp);
                ggml_tensor * phi = ggml_mul(ctx0, th_rep, pos_rep);                   // {hs,H,T}
                ggml_tensor * c   = ggml_cos(ctx0, phi);
                ggml_tensor * s   = ggml_mul(ctx0, ggml_sin(ctx0, phi), ax);           // sin*u
                ggml_tensor * pr  = ggml_reshape_3d(ctx0, p.first,  hs, H, n_tok);
                ggml_tensor * pi  = ggml_reshape_3d(ctx0, p.second, hs, H, n_tok);
                return {
                    ggml_sub(ctx0, ggml_mul(ctx0, pr, c), ggml_mul(ctx0, pi, s)),
                    ggml_add(ctx0, ggml_mul(ctx0, pr, s), ggml_mul(ctx0, pi, c)),
                };
            };

            const plane q_r = gyrope(q);
            const plane k_r = gyrope(k);

            // flatten to real head channels {2hs, H, T}: [real channels | imag channels]
            ggml_tensor * qf = ggml_concat(ctx0, q_r.first,  q_r.second, 0);
            ggml_tensor * kf = ggml_concat(ctx0, k_r.first,  k_r.second, 0);
            ggml_tensor * vf = ggml_concat(ctx0,
                    ggml_reshape_3d(ctx0, v.first,  hs, H, n_tok),
                    ggml_reshape_3d(ctx0, v.second, hs, H, n_tok), 0);

            // out_proj is folded into a real matrix that build_attn applies (plane-major out)
            ggml_tensor * attn = build_attn(inp_attn, L.out_proj_w, L.out_proj_b, nullptr,
                    qf, kf, vf, nullptr, nullptr, nullptr, 1.0f/std::sqrt(2.0f*hs), il);   // {2C, T}

            ggml_tensor * o_r = ggml_view_2d(ctx0, attn, C, n_tok, attn->nb[1], 0);
            ggml_tensor * o_i = ggml_view_2d(ctx0, attn, C, n_tok, attn->nb[1], (size_t) C * ggml_element_size(attn));

            const plane o_n = hyper_rms_norm({o_r, o_i}, L.attn_norm);
            x = { ggml_add(ctx0, x.first, o_n.first), ggml_add(ctx0, x.second, o_n.second) };
        }

        // ---- SAIL: w3(cd_mul(w1(x), w2(x))) ---------------------------------
        const plane a = cmul_lin(x, L.gate_w_re, L.gate_w_im, L.gate_b_re, L.gate_b_im);
        const plane b = cmul_lin(x, L.up_w_re,   L.up_w_im,   L.up_b_re,   L.up_b_im);

        const plane p = {
            ggml_sub(ctx0, ggml_mul(ctx0, a.first, b.first), ggml_mul(ctx0, a.second, b.second)),
            ggml_add(ctx0, ggml_mul(ctx0, a.first, b.second), ggml_mul(ctx0, a.second, b.first)),
        };

        const plane f = cmul_lin(p, L.down_w_re, L.down_w_im, L.down_b_re, L.down_b_im);
        const plane f_n = hyper_rms_norm(f, L.ffn_norm);
        x = { ggml_add(ctx0, x.first, f_n.first), ggml_add(ctx0, x.second, f_n.second) };
    }

    const plane x_n = hyper_rms_norm(x, m.output_norm);

    ggml_tensor * logits;
    if (hijack) {
        // complex trunk -> plane-major real [real C, imag C] -> bridge readout -> tied teacher head
        ggml_tensor * cat = ggml_concat(ctx0, x_n.first, x_n.second, 0);      // {2C, T}
        ggml_tensor * z = ggml_mul_mat(ctx0, m.bridge_out_w, cat);            // {teacher_d, T}
        if (m.head_norm) {
            z = ggml_rms_norm(ctx0, z, m.teacher_norm_eps);
            z = ggml_mul(ctx0, z, m.bridge_norm_w);
        }
        logits = ggml_mul_mat(ctx0, m.hijack_embd, z);                        // {V, T}
    } else {
        // output.weight is plane-major: [all real C rows, all imag C rows]
        const size_t nbytes_c = ggml_element_size(m.output) * C;
        ggml_tensor * w_re = ggml_view_2d(ctx0, m.output, C, n_vocab, m.output->nb[1], 0);
        ggml_tensor * w_im = ggml_view_2d(ctx0, m.output, C, n_vocab, m.output->nb[1], nbytes_c);

        logits = ggml_add(ctx0,
                ggml_mul_mat(ctx0, w_re, x_n.first),
                ggml_mul_mat(ctx0, w_im, x_n.second));
    }

    if (inp_out_ids) {
        logits = ggml_get_rows(ctx0, logits, inp_out_ids);
    }

    cb(logits, "result_output", -1);

    res->t_logits = logits;
    res->t_embd   = logits;
}
