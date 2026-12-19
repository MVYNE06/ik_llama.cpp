#include "../llama-build-context.h"
#include "../llama-model.h"
#include "../llama-context.h"

// Bienenelfe-1 / Kolibri-1 (Aleph-Alpha): bilingual MoE reasoning model.
// 4:1 sliding-window / global attention with RoPE on sliding layers only (NoPE on global layers),
// per-head QK-norm, sandwich RMSNorms (post_attention_norm, post_ffw_norm), shared SiLU expert,
// and SIGMOID_LOGIT_ADD routing (top-k on logits + exp_probs_b, weights from unbiased sigmoid(logits)).
ggml_cgraph * llm_build_context::build_bienenelfe1() {
    ggml_cgraph * gf = new_graph_custom();

    const int64_t n_embd_head = hparams.n_embd_head_v(0);
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k(0));

    ggml_tensor * inpL = llm_build_inp_embd(ctx0, lctx, hparams, batch, model.tok_embd, cb);

    ggml_tensor * inp_pos = build_inp_pos();

    ggml_tensor * KQ_mask     = build_inp_KQ_mask();
    ggml_tensor * KQ_mask_swa = hparams.n_swa > 0
        ? kv_self.any_compacted()
            ? build_swa_mask_for_graph(hparams.n_swa, true)
            : build_inp_KQ_mask_swa()
        : nullptr;

    ggml_tensor * inp_out_ids = n_tokens > 1 ? build_inp_out_ids() : nullptr;

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        const bool is_swa = hparams.swa_layers[il] != 0;
        ggml_tensor * KQ_mask_l = is_swa ? KQ_mask_swa : KQ_mask;

        // QK-norm, then RoPE on sliding layers only: global layers are NoPE.
        // Sandwich post_attention_norm runs before the residual add (post_norm_eps <= 0 uses hparams.f_norm_rms_eps).
        ggml_tensor * cur = build_std_attention(gf, layer.attn_norm, inpL,
                is_swa ? inp_pos : nullptr, il == n_layer - 1 ? inp_out_ids : nullptr, nullptr,
                KQ_mask_l, nullptr, nullptr, kq_scale, 0.0f,
                is_swa ? (int) hparams.n_swa : 0, il, is_swa, false, true, false, false,
                layer.attn_post_norm, -1, 0.0f);

        ggml_tensor * ffn_inp = cur;

        cur = llm_build_norm(ctx0, ffn_inp, hparams, layer.ffn_norm, nullptr, LLM_NORM_RMS, cb, il);
        cb(cur, "ffn_norm", il);

        if (cur->type != GGML_TYPE_F32) {
            cur = ggml_cast(ctx0, cur, GGML_TYPE_F32);
        }

        // SIGMOID_LOGIT_ADD: router runs in f32; top-k selects on (logits + exp_probs_b),
        // while expert weights use unbiased sigmoid(logits) via llm_build_moe_ffn.
        ggml_tensor * logits = llm_build_lora_mm(lctx, ctx0, layer.ffn_gate_inp, cur);
        ggml_mul_mat_set_prec(logits, GGML_PREC_F32);
        cb(logits, "ffn_moe_logits", il);

        ggml_tensor * selection = ggml_add(ctx0, logits, layer.ffn_exp_probs_b);
        cb(selection, "ffn_moe_logits_biased", il);

        ggml_tensor * selected = ggml_top_k(ctx0, selection, n_expert_used);
        cb(selected, "ffn_moe_topk", il);

        ggml_tensor * moe_out = llm_build_moe_ffn(ctx0, lctx, cur,
                nullptr, nullptr,
                layer.ffn_up_exps,   nullptr,
                layer.ffn_gate_exps, nullptr,
                layer.ffn_down_exps, nullptr,
                nullptr,
                n_expert, n_expert_used,
                LLM_FFN_SILU, hparams.expert_weights_norm, true, 1.0f,
                (llm_expert_gating_func_type) hparams.expert_gating_func,
                cb, il, gf, false,
                layer.ffn_up_gate_exps, nullptr,
                logits, nullptr, selected);
        cb(moe_out, "ffn_moe_out", il);

        ggml_tensor * shared = llm_build_ffn(ctx0, lctx, nullptr, cur,
                layer.ffn_up_shexp,   nullptr, nullptr,
                layer.ffn_gate_shexp, nullptr, nullptr,
                layer.ffn_down_shexp, nullptr, nullptr,
                nullptr,
                LLM_FFN_SILU, LLM_FFN_PAR, cb, il, gf, false);
        cb(shared, "ffn_shexp_out", il);

        cur = ggml_add(ctx0, moe_out, shared);
        cur = llm_build_norm(ctx0, cur, hparams, layer.ffn_post_norm, nullptr, LLM_NORM_RMS, cb, il);
        cb(cur, "ffn_post_norm", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = lctx.cvec.apply_to(ctx0, cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    ggml_tensor * cur = build_output(lctx, ctx0, inpL, model.output, model.output_norm, cb);
    cb(cur, "result_output", -1);

    ggml_build_forward_expand(gf, cur);

    return gf;
}
