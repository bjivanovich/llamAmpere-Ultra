#pragma once

// Native Qwen-Memory-Lab (QML) Stage-1 Latent Gate hook for llama-server.
// Mirrors tools/qml-eval/qml-eval.cpp binary formats (.qmlw adapter & .qmem bank)
// and executes zero-token hidden-state capture inside ggml cb_eval on the loaded model.

#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#pragma pack(push, 1)
struct server_qmlw_header {
    char     magic[4];
    uint32_t version;
    uint32_t d_model;
    uint32_t d_c;
    uint32_t num_branches;
    uint32_t num_loop_passes;
    int32_t  query_layer;
    int32_t  injection_layer;
    int32_t  logical_injection_slot;
    uint32_t variant_code;
    int32_t  target_loop_pass;
    float    attn_scale;
    float    null_logit;
};

struct server_qmlm_header {
    char     magic[4];
    uint32_t version;
    uint32_t num_vectors;
    uint32_t d_c;
};
#pragma pack(pop)

struct server_qml_route_result {
    bool valid         = false;
    uint32_t num_slots = 0;
    uint32_t best_slot = 0;
    float best_prob    = 0.0f;
    float null_prob    = 1.0f;
    std::vector<std::pair<uint32_t, float>> top_slots;
};

struct server_qml_state {
    bool loaded = false;
    std::string weights_path;
    std::string default_bank_path;
    std::string query_tensor_primary;
    std::string query_tensor_alt;

    server_qmlw_header hdr{};
    std::vector<float> w_q; // (d_c, d_model) row-major

    // Cached .qmem banks by path -> flat f32 (num_vectors * d_c)
    std::unordered_map<std::string, std::vector<float>> banks;

    // Active single-pass capture state (main inference thread only)
    bool active       = false;
    bool captured     = false;
    int64_t n_tokens  = 0;
    int64_t tok_index = 0;
    std::vector<float> h_capture; // (num_branches * d_model)

    bool load_weights(const std::string & path) {
        std::ifstream fh(path, std::ios::binary);
        if (!fh.is_open()) {
            return false;
        }
        server_qmlw_header h{};
        fh.read(reinterpret_cast<char *>(&h), sizeof(h));
        if (!fh || std::memcmp(h.magic, "QMLW", 4) != 0 || h.version != 1) {
            return false;
        }
        const size_t wq_count = (size_t) h.d_c * (size_t) h.d_model;
        std::vector<ggml_fp16_t> buf_q(wq_count);
        fh.read(reinterpret_cast<char *>(buf_q.data()), wq_count * sizeof(ggml_fp16_t));
        if (!fh) {
            return false;
        }
        w_q.resize(wq_count);
        for (size_t i = 0; i < wq_count; ++i) {
            w_q[i] = ggml_fp16_to_fp32(buf_q[i]);
        }
        hdr = h;
        weights_path = path;
        query_tensor_primary = (hdr.num_branches > 1)
            ? ("hc_combine-" + std::to_string(hdr.query_layer))
            : ("l_out-"      + std::to_string(hdr.query_layer));
        query_tensor_alt = (hdr.num_branches > 1)
            ? ("hc_out-"     + std::to_string(hdr.query_layer))
            : ("l_out-"      + std::to_string(hdr.query_layer));
        loaded = true;
        return true;
    }

    const std::vector<float> * get_or_load_bank(const std::string & path) {
        if (path.empty() || !loaded) {
            return nullptr;
        }
        auto it = banks.find(path);
        if (it != banks.end()) {
            return &it->second;
        }
        std::ifstream fh(path, std::ios::binary);
        if (!fh.is_open()) {
            return nullptr;
        }
        server_qmlm_header bh{};
        fh.read(reinterpret_cast<char *>(&bh), sizeof(bh));
        if (!fh || std::memcmp(bh.magic, "QMLM", 4) != 0 || bh.version != 1 || bh.d_c != hdr.d_c) {
            return nullptr;
        }
        const size_t total = (size_t) bh.num_vectors * (size_t) bh.d_c;
        std::vector<ggml_fp16_t> buf(total);
        fh.read(reinterpret_cast<char *>(buf.data()), total * sizeof(ggml_fp16_t));
        if (!fh) {
            return nullptr;
        }
        std::vector<float> f32(total);
        for (size_t i = 0; i < total; ++i) {
            f32[i] = ggml_fp16_to_fp32(buf[i]);
        }
        auto res = banks.emplace(path, std::move(f32));
        return &res.first->second;
    }

    void begin_capture(int64_t batch_tokens, int64_t target_tok) {
        n_tokens  = batch_tokens;
        tok_index = std::clamp<int64_t>(target_tok, 0, std::max<int64_t>(0, batch_tokens - 1));
        captured  = false;
        h_capture.assign((size_t) hdr.d_model * (size_t) hdr.num_branches, 0.0f);
        active    = true;
    }

    void end_capture() {
        active = false;
    }

    bool shape_matches(const struct ggml_tensor * t) const {
        if (t->ne[0] != (int64_t) hdr.d_model || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16)) {
            return false;
        }
        if (hdr.num_branches == 1) {
            return t->ne[1] == n_tokens;
        }
        return t->ne[1] == (int64_t) hdr.num_branches && t->ne[2] == n_tokens;
    }

    size_t token_byte_offset(const struct ggml_tensor * t, int64_t tok) const {
        return hdr.num_branches == 1
            ? (size_t) tok * t->nb[1]
            : (size_t) tok * t->nb[2];
    }

    // Projects captured h_lq (averaging across HC branches if B > 1) into unit-normalized d_c vector.
    std::vector<float> project_query() const {
        const uint32_t D = hdr.d_model;
        const uint32_t C = hdr.d_c;
        const uint32_t B = hdr.num_branches;
        std::vector<float> q_c(C, 0.0f);
        if (!captured || h_capture.size() < (size_t) D * B) {
            return q_c;
        }

        std::vector<float> trunk(D, 0.0f);
        if (B == 1) {
            std::memcpy(trunk.data(), h_capture.data(), D * sizeof(float));
        } else {
            const float inv_b = 1.0f / (float) B;
            for (uint32_t b = 0; b < B; ++b) {
                const float * row = h_capture.data() + (size_t) b * D;
                for (uint32_t d = 0; d < D; ++d) {
                    trunk[d] += row[d] * inv_b;
                }
            }
        }

        double norm_sq = 0.0;
        for (uint32_t c = 0; c < C; ++c) {
            const float * wrow = w_q.data() + (size_t) c * D;
            double acc = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                acc += (double) wrow[d] * (double) trunk[d];
            }
            q_c[c] = (float) acc;
            norm_sq += acc * acc;
        }
        const float inv_norm = norm_sq > 1e-12 ? (float) (1.0 / std::sqrt(norm_sq)) : 0.0f;
        for (uint32_t c = 0; c < C; ++c) {
            q_c[c] *= inv_norm;
        }
        return q_c;
    }

    server_qml_route_result route_with_bank(
        const std::vector<float> & q_c,
        const std::vector<float> & bank_f32,
        int32_t top_k
    ) const {
        server_qml_route_result out;
        const uint32_t C = hdr.d_c;
        if (C == 0 || q_c.size() != C || bank_f32.size() < C) {
            return out;
        }
        const uint32_t K = (uint32_t) (bank_f32.size() / C);
        if (K == 0) {
            return out;
        }

        const float scale = std::clamp(hdr.attn_scale, 1.0f, 50.0f);
        std::vector<float> logits(K + 1);
        float max_logit = -std::numeric_limits<float>::infinity();
        for (uint32_t k = 0; k < K; ++k) {
            const float * mrow = bank_f32.data() + (size_t) k * C;
            double dot = 0.0;
            for (uint32_t c = 0; c < C; ++c) {
                dot += (double) q_c[c] * (double) mrow[c];
            }
            logits[k] = (float) dot * scale;
            max_logit = std::max(max_logit, logits[k]);
        }
        logits[K] = hdr.null_logit;
        max_logit = std::max(max_logit, logits[K]);

        std::vector<float> probs(K + 1);
        double sum_exp = 0.0;
        for (uint32_t k = 0; k <= K; ++k) {
            probs[k] = std::exp(logits[k] - max_logit);
            sum_exp += probs[k];
        }
        const float inv_sum = (float) (1.0 / std::max(sum_exp, 1e-12));
        for (uint32_t k = 0; k <= K; ++k) {
            probs[k] *= inv_sum;
        }

        out.valid     = true;
        out.num_slots = K;
        out.null_prob = probs[K];

        std::vector<std::pair<uint32_t, float>> ranked(K);
        for (uint32_t k = 0; k < K; ++k) {
            ranked[k] = { k, probs[k] };
        }
        const size_t keep = std::min<size_t>(K, (size_t) std::max<int32_t>(1, top_k));
        std::partial_sort(
            ranked.begin(), ranked.begin() + keep, ranked.end(),
            [](const auto & a, const auto & b) { return a.second > b.second; }
        );
        out.best_slot = ranked[0].first;
        out.best_prob = ranked[0].second;
        out.top_slots.assign(ranked.begin(), ranked.begin() + keep);
        return out;
    }
};

static inline bool cb_eval_server_qml(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<server_qml_state *>(user_data);
    if (!st || !st->active || st->captured) {
        return false;
    }
    const bool match = (st->query_tensor_primary == t->name) || (st->query_tensor_alt == t->name);
    if (ask) {
        return match;
    }
    if (!match || !st->shape_matches(t)) {
        return true;
    }
    if (t->type == GGML_TYPE_F32) {
        const size_t n_bytes = st->h_capture.size() * sizeof(float);
        ggml_backend_tensor_get(t, st->h_capture.data(), st->token_byte_offset(t, st->tok_index), n_bytes);
    } else if (t->type == GGML_TYPE_F16) {
        const size_t n_elems = st->h_capture.size();
        std::vector<ggml_fp16_t> tmp(n_elems);
        ggml_backend_tensor_get(t, tmp.data(), st->token_byte_offset(t, st->tok_index), n_elems * sizeof(ggml_fp16_t));
        for (size_t i = 0; i < n_elems; ++i) {
            st->h_capture[i] = ggml_fp16_to_fp32(tmp[i]);
        }
    } else {
        return true;
    }
    st->captured = true;
    return true;
}

// ---------------------------------------------------------------------------
// Sthiti Checked-Lesson Runtime Injection & Raw Layer Capture (CUDA-Graph-safe)
//
// Applies one or more closed-form Sthiti lessons inside a target decoder layer:
//     h <- h + (g * gamma_scale) * tanh((lo_r(h) - lo_p(h)) / 2) * sigmoid(lo_f(h)) * d
// Loop-pass safe (supports Qwen3.5/3.8 single-pass AND Inkling 2 Mini looped layers).
// ---------------------------------------------------------------------------

struct server_sthiti_lesson {
    float g  = 1.0f;
    float c  = 0.0f;
    float cp = 0.0f;
    float cf = 0.0f;
    std::vector<float> w;   // required: right-option probe weights (d_model)
    std::vector<float> d;   // required: causal lever vector (d_model)
    std::vector<float> wp;  // optional: model-pick probe weights (d_model)
    std::vector<float> wf;  // optional: subject-gate probe weights (d_model)
};

struct server_sthiti_state {
    bool loaded = false;
    int32_t layer = -1;
    int32_t target_loop_pass = 0;
    uint32_t d_model = 0;
    uint32_t num_branches = 1;
    std::string where = "opt"; // "opt" | "all"
    std::string target_tensor_primary;
    std::string target_tensor_alt;
    std::vector<server_sthiti_lesson> lessons;

    // Active per-eval dynamic hook state (main inference thread only)
    bool active = false;
    bool apply_lessons = true;
    bool capture_states = false;
    bool injected = false;
    bool captured = false;
    float gamma_scale = 1.0f;
    int32_t pass_counter = 0;
    int32_t eval_layer_override = -1;
    int32_t eval_loop_pass = 0;
    std::string eval_tensor_primary;
    std::string eval_tensor_alt;
    int64_t n_tokens = 0;
    std::vector<int64_t> positions;
    std::vector<std::vector<float>> captured_states;

    void configure_tensors(int32_t lyr, uint32_t branches, std::string & prim, std::string & alt) const {
        if (branches > 1) {
            prim = "hc_combine-" + std::to_string(lyr);
            alt  = "hc_out-"     + std::to_string(lyr);
        } else {
            prim = "l_out-"      + std::to_string(lyr);
            alt  = "l_out-"      + std::to_string(lyr);
        }
    }

    void set_lessons(
        int32_t lyr,
        int32_t loop_pass,
        uint32_t branches,
        const std::string & where_mode,
        std::vector<server_sthiti_lesson> && items
    ) {
        layer            = lyr;
        target_loop_pass = loop_pass;
        num_branches     = std::max<uint32_t>(1, branches);
        where            = (where_mode == "all") ? "all" : "opt";
        d_model          = items.empty() ? 0 : (uint32_t) items[0].d.size();
        lessons          = std::move(items);
        configure_tensors(layer, num_branches, target_tensor_primary, target_tensor_alt);
        loaded           = !lessons.empty() && d_model > 0 && layer >= 0;
    }

    void begin_eval(
        int64_t batch_tokens,
        const std::vector<int64_t> & opt_positions,
        bool do_apply,
        bool do_capture,
        float g_scale,
        int32_t layer_override,
        int32_t loop_pass_override
    ) {
        n_tokens            = batch_tokens;
        positions           = opt_positions;
        apply_lessons       = do_apply && loaded;
        capture_states      = do_capture;
        gamma_scale         = g_scale;
        pass_counter        = 0;
        injected            = false;
        captured            = false;
        captured_states.clear();

        const int32_t eff_layer = (layer_override >= 0) ? layer_override : layer;
        eval_layer_override     = eff_layer;
        eval_loop_pass          = (loop_pass_override >= 0) ? loop_pass_override : target_loop_pass;
        configure_tensors(eff_layer, num_branches, eval_tensor_primary, eval_tensor_alt);
        active = (eff_layer >= 0) && (apply_lessons || capture_states);
    }

    void end_eval() {
        active = false;
    }

    static inline double dot_f32(const std::vector<float> & a, const float * b, size_t n) {
        double acc = 0.0;
        for (size_t i = 0; i < n; ++i) {
            acc += (double) a[i] * (double) b[i];
        }
        return acc;
    }

    void apply_lessons_to_vec(float * h, size_t D) const {
        for (const auto & L : lessons) {
            if (L.w.size() != D || L.d.size() != D) {
                continue;
            }
            double lo = dot_f32(L.w, h, D) + (double) L.c;
            if (L.wp.size() == D) {
                lo -= (dot_f32(L.wp, h, D) + (double) L.cp);
            }
            double s = std::tanh(lo * 0.5);
            if (L.wf.size() == D) {
                double g_in = std::clamp(dot_f32(L.wf, h, D) + (double) L.cf, -60.0, 60.0);
                s *= 1.0 / (1.0 + std::exp(-g_in));
            }
            const double coeff = (double) L.g * (double) gamma_scale * s;
            for (size_t i = 0; i < D; ++i) {
                h[i] += (float) (coeff * (double) L.d[i]);
            }
        }
    }
};

static inline bool cb_eval_server_sthiti(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<server_sthiti_state *>(user_data);
    if (!st || !st->active) {
        return false;
    }
    const bool match = (st->eval_tensor_primary == t->name) || (st->eval_tensor_alt == t->name);
    if (ask) {
        return match;
    }
    if (!match) {
        return true;
    }
    const int32_t cur_pass = st->pass_counter++;
    if (cur_pass != st->eval_loop_pass) {
        return true;
    }
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) {
        return true;
    }
    const size_t D = (size_t) t->ne[0];
    const int64_t tok_dim = (st->num_branches == 1) ? t->ne[1] : t->ne[2];
    if (tok_dim != st->n_tokens) {
        return true;
    }
    const size_t tok_stride = (st->num_branches == 1) ? t->nb[1] : t->nb[2];

    std::vector<int64_t> target_pos;
    if (st->apply_lessons && st->where == "all") {
        target_pos.reserve((size_t) tok_dim);
        for (int64_t p = 0; p < tok_dim; ++p) {
            target_pos.push_back(p);
        }
    } else {
        target_pos = st->positions;
    }

    std::vector<float> h_buf(D, 0.0f);
    std::vector<ggml_fp16_t> h16_buf;
    if (t->type == GGML_TYPE_F16) {
        h16_buf.resize(D);
    }

    if (st->apply_lessons && !st->lessons.empty() && D == (size_t) st->d_model) {
        for (int64_t pos : target_pos) {
            if (pos < 0 || pos >= tok_dim) {
                continue;
            }
            const size_t off = (size_t) pos * tok_stride;
            if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_get(t, h_buf.data(), off, D * sizeof(float));
                st->apply_lessons_to_vec(h_buf.data(), D);
                ggml_backend_tensor_set(t, h_buf.data(), off, D * sizeof(float));
            } else {
                ggml_backend_tensor_get(t, h16_buf.data(), off, D * sizeof(ggml_fp16_t));
                for (size_t i = 0; i < D; ++i) {
                    h_buf[i] = ggml_fp16_to_fp32(h16_buf[i]);
                }
                st->apply_lessons_to_vec(h_buf.data(), D);
                for (size_t i = 0; i < D; ++i) {
                    h16_buf[i] = ggml_fp32_to_fp16(h_buf[i]);
                }
                ggml_backend_tensor_set(t, h16_buf.data(), off, D * sizeof(ggml_fp16_t));
            }
        }
        st->injected = true;
    }

    if (st->capture_states) {
        const auto & cap_pos = st->positions.empty()
            ? std::vector<int64_t>{ tok_dim - 1 }
            : st->positions;
        st->captured_states.clear();
        st->captured_states.reserve(cap_pos.size());
        for (int64_t pos : cap_pos) {
            if (pos < 0 || pos >= tok_dim) {
                continue;
            }
            const size_t off = (size_t) pos * tok_stride;
            std::vector<float> out_vec(D, 0.0f);
            if (t->type == GGML_TYPE_F32) {
                ggml_backend_tensor_get(t, out_vec.data(), off, D * sizeof(float));
            } else {
                ggml_backend_tensor_get(t, h16_buf.data(), off, D * sizeof(ggml_fp16_t));
                for (size_t i = 0; i < D; ++i) {
                    out_vec[i] = ggml_fp16_to_fp32(h16_buf[i]);
                }
            }
            st->captured_states.push_back(std::move(out_vec));
        }
        st->captured = !st->captured_states.empty();
    }

    return true;
}
