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
