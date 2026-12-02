// Qwen-Memory-Lab (QML) live zero-token & hybrid-triggered evaluator for llamAmpere-Ultra.
// Supports two evaluation modes:
//   Default:        no_memory vs rag_text vs latent_injection (single-vector residual add)
//   --qml-hybrid:   Two-stage Latent-Triggered Hybrid Memory (ADR-001):
//                   Stage 1: W_q + attn_logit_scale + null_memory_logit routes blindly inside layer L_q.
//                   Stage 2: If triggered (p_null < threshold), restores pre-computed KV/recurrent state
//                            for ONLY the winning top-1 memory fact (via llama_state_seq_set_data) and
//                            continues decoding only the query tokens.
//                   Compares: no_memory vs rag_top5 vs rag_oracle vs hybrid_triggered.

#include "ggml.h"
#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

using json = nlohmann::json;

#pragma pack(push, 1)
struct qmlw_header {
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

struct qmlm_header {
    char     magic[4];
    uint32_t version;
    uint32_t num_vectors;
    uint32_t d_c;
};
#pragma pack(pop)

struct route_output {
    uint32_t best_slot = 0;
    float best_prob    = 0.0f;
    float null_prob    = 1.0f;
    float pos_prob     = 0.0f;
    std::vector<float> slot_probs; // probabilities for memory slots 0..K-1
    bool valid         = false;
};

struct qml_adapter {
    qmlw_header hdr{};
    std::vector<float> w_q;        // (d_c, d_model) row-major
    std::vector<float> w_o;        // (d_model, d_c) or (num_branches, d_model, d_c)
    std::vector<float> gate_raw;   // scalar (1), per-branch (num_branches), or per-pass
    bool per_branch_wo = false;

    static float sigmoid(float x) {
        return 1.0f / (1.0f + std::exp(-x));
    }

    bool load(const std::string & path) {
        std::ifstream fh(path, std::ios::binary);
        if (!fh.is_open()) {
            fprintf(stderr, "qml-eval: unable to open adapter file: %s\n", path.c_str());
            return false;
        }
        fh.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
        if (!fh || std::memcmp(hdr.magic, "QMLW", 4) != 0 || hdr.version != 1) {
            fprintf(stderr, "qml-eval: invalid QMLW header in %s\n", path.c_str());
            return false;
        }
        per_branch_wo = (hdr.variant_code == 3 && hdr.num_branches > 1);

        const size_t wq_count = (size_t) hdr.d_c * hdr.d_model;
        std::vector<ggml_fp16_t> buf_q(wq_count);
        fh.read(reinterpret_cast<char *>(buf_q.data()), wq_count * sizeof(ggml_fp16_t));
        w_q.resize(wq_count);
        for (size_t i = 0; i < wq_count; ++i) {
            w_q[i] = ggml_fp16_to_fp32(buf_q[i]);
        }

        const size_t wo_mult  = per_branch_wo ? hdr.num_branches : 1;
        const size_t wo_count = wo_mult * (size_t) hdr.d_model * hdr.d_c;
        std::vector<ggml_fp16_t> buf_o(wo_count);
        fh.read(reinterpret_cast<char *>(buf_o.data()), wo_count * sizeof(ggml_fp16_t));
        w_o.resize(wo_count);
        for (size_t i = 0; i < wo_count; ++i) {
            w_o[i] = ggml_fp16_to_fp32(buf_o[i]);
        }

        uint32_t gate_len = 0;
        fh.read(reinterpret_cast<char *>(&gate_len), sizeof(gate_len));
        gate_raw.resize(gate_len);
        fh.read(reinterpret_cast<char *>(gate_raw.data()), gate_len * sizeof(float));
        return fh.good();
    }

    // Stage 1: Zero-token latent routing using W_q + attn_scale + null_logit only.
    route_output route_only(
        const float * h_lq_branches,
        const float * v_mem,
        uint32_t K,
        uint32_t pos_count,
        std::vector<float> * out_probs = nullptr
    ) const {
        route_output ro;
        const uint32_t D = hdr.d_model;
        const uint32_t C = hdr.d_c;
        const uint32_t B = hdr.num_branches;
        if (K == 0) {
            return ro;
        }

        std::vector<float> trunk(D, 0.0f);
        if (B == 1) {
            std::memcpy(trunk.data(), h_lq_branches, D * sizeof(float));
        } else {
            const float inv_b = 1.0f / (float) B;
            for (uint32_t b = 0; b < B; ++b) {
                const float * row = h_lq_branches + (size_t) b * D;
                for (uint32_t d = 0; d < D; ++d) {
                    trunk[d] += row[d] * inv_b;
                }
            }
        }

        std::vector<float> q_c(C, 0.0f);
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

        const float scale = std::clamp(hdr.attn_scale, 1.0f, 50.0f);
        std::vector<float> logits(K + 1);
        float max_logit = -std::numeric_limits<float>::infinity();
        for (uint32_t k = 0; k < K; ++k) {
            const float * mrow = v_mem + (size_t) k * C;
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

        ro.null_prob = probs[K];
        ro.best_slot = 0;
        ro.best_prob = probs[0];
        for (uint32_t k = 1; k < K; ++k) {
            if (probs[k] > ro.best_prob) {
                ro.best_prob = probs[k];
                ro.best_slot = k;
            }
        }
        ro.pos_prob = 0.0f;
        for (uint32_t k = 0; k < std::min(K, pos_count); ++k) {
            ro.pos_prob += probs[k];
        }
        ro.slot_probs.assign(probs.begin(), probs.begin() + K);
        ro.valid = true;
        if (out_probs != nullptr) {
            *out_probs = std::move(probs);
        }
        return ro;
    }

    void compute_delta(
        const float * h_lq_branches,
        const float * v_mem,
        uint32_t K,
        uint32_t pos_count,
        float alpha_scale,
        std::vector<float> & out_delta,
        float & out_pos_prob,
        float & out_null_prob
    ) const {
        const uint32_t D = hdr.d_model;
        const uint32_t C = hdr.d_c;
        const uint32_t B = hdr.num_branches;
        out_delta.assign((size_t) D * B, 0.0f);
        out_pos_prob  = 0.0f;
        out_null_prob = 1.0f;
        if (K == 0 || alpha_scale == 0.0f) {
            return;
        }

        std::vector<float> probs;
        route_output ro = route_only(h_lq_branches, v_mem, K, pos_count, &probs);
        out_pos_prob  = ro.pos_prob;
        out_null_prob = ro.null_prob;

        std::vector<float> m_c(C, 0.0f);
        for (uint32_t k = 0; k < K; ++k) {
            const float p = probs[k];
            const float * mrow = v_mem + (size_t) k * C;
            for (uint32_t c = 0; c < C; ++c) {
                m_c[c] += p * mrow[c];
            }
        }

        if (B == 1) {
            const float alpha = (gate_raw.empty() ? 0.0f : sigmoid(gate_raw[0])) * alpha_scale;
            for (uint32_t d = 0; d < D; ++d) {
                const float * wrow = w_o.data() + (size_t) d * C;
                double acc = 0.0;
                for (uint32_t c = 0; c < C; ++c) {
                    acc += (double) wrow[c] * (double) m_c[c];
                }
                out_delta[d] = (float) acc * alpha;
            }
        } else {
            std::vector<float> trunk_delta(D, 0.0f);
            if (!per_branch_wo) {
                for (uint32_t d = 0; d < D; ++d) {
                    const float * wrow = w_o.data() + (size_t) d * C;
                    double acc = 0.0;
                    for (uint32_t c = 0; c < C; ++c) {
                        acc += (double) wrow[c] * (double) m_c[c];
                    }
                    trunk_delta[d] = (float) acc;
                }
            }
            for (uint32_t b = 0; b < B; ++b) {
                float alpha_b = 0.0f;
                if (gate_raw.size() >= B) alpha_b = sigmoid(gate_raw[b]) * alpha_scale;
                else if (!gate_raw.empty()) alpha_b = sigmoid(gate_raw[0]) * alpha_scale;
                float * dst = out_delta.data() + (size_t) b * D;
                if (per_branch_wo) {
                    const float * wo_b = w_o.data() + (size_t) b * D * C;
                    for (uint32_t d = 0; d < D; ++d) {
                        const float * wrow = wo_b + (size_t) d * C;
                        double acc = 0.0;
                        for (uint32_t c = 0; c < C; ++c) {
                            acc += (double) wrow[c] * (double) m_c[c];
                        }
                        dst[d] = (float) acc * alpha_b;
                    }
                } else {
                    for (uint32_t d = 0; d < D; ++d) {
                        dst[d] = trunk_delta[d] * alpha_b;
                    }
                }
            }
        }
    }
};

struct eval_sample {
    uint32_t eval_index = 0;
    std::string sample_id;
    std::string source;
    std::string language;
    bool is_negative_control = false;
    std::string student_prompt;
    std::string teacher_prompt;
    std::string expected_answer;
    std::vector<std::string> candidate_facts;
    uint32_t memory_offset  = 0;
    uint32_t memory_count   = 0;
    uint32_t positive_count = 0;
};

struct inject_state {
    const qml_adapter * adapter = nullptr;
    const float * mem_bank      = nullptr;
    std::string query_tensor;
    std::string inj_tensor;
    uint32_t d_model      = 0;
    uint32_t num_branches = 1;

    bool active           = false;
    bool route_only_mode  = false;
    float alpha_scale     = 1.0f;
    int64_t n_tokens      = 0;
    int64_t inject_start  = 0;
    int64_t inject_end    = 0;
    uint32_t mem_offset   = 0;
    uint32_t mem_count    = 0;
    uint32_t pos_count    = 0;

    bool got_q = false;
    bool did_inject = false;
    std::vector<std::vector<float>> pending_deltas;
    route_output last_route;
    float last_pos_prob  = 0.0f;
    float last_null_prob = 1.0f;

    void configure_pass(int64_t batch_tokens, int64_t start_tok, int64_t end_tok,
                        uint32_t m_off, uint32_t m_cnt, uint32_t p_cnt,
                        bool enable, float scale = 1.0f, bool route_only = false) {
        active          = enable;
        route_only_mode = route_only;
        alpha_scale     = scale;
        n_tokens        = batch_tokens;
        inject_start    = start_tok;
        inject_end      = end_tok;
        mem_offset      = m_off;
        mem_count       = m_cnt;
        pos_count       = p_cnt;
        got_q           = false;
        did_inject      = false;
        pending_deltas.clear();
        last_route      = route_output{};
        last_pos_prob   = 0.0f;
        last_null_prob  = 1.0f;
    }

    bool shape_matches(const struct ggml_tensor * t) const {
        if (t->ne[0] != (int64_t) d_model || t->type != GGML_TYPE_F32) return false;
        if (num_branches == 1) return t->ne[1] == n_tokens;
        return t->ne[1] == (int64_t) num_branches && t->ne[2] == n_tokens;
    }

    size_t token_byte_offset(const struct ggml_tensor * t, int64_t tok) const {
        return num_branches == 1 ? (size_t) tok * t->nb[1] : (size_t) tok * t->nb[2];
    }
};

static bool cb_eval_inject(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<inject_state *>(user_data);
    if (!st->active) return false;

    const bool is_q   = (st->query_tensor == t->name);
    const bool is_inj = (!st->route_only_mode) && (st->inj_tensor == t->name);
    if (ask) {
        return is_q || is_inj;
    }
    if (!st->shape_matches(t)) return true;

    const size_t n_elems = (size_t) st->d_model * st->num_branches;
    const size_t n_bytes = n_elems * sizeof(float);
    const int64_t s0 = std::max<int64_t>(0, st->inject_start);
    const int64_t s1 = std::min<int64_t>(st->n_tokens, st->inject_end);
    if (s0 >= s1) return true;

    if (is_q && !st->got_q) {
        std::vector<float> h_buf(n_elems);
        const float * v_mem = st->mem_bank + (size_t) st->mem_offset * st->adapter->hdr.d_c;
        if (st->route_only_mode) {
            ggml_backend_tensor_get(t, h_buf.data(), st->token_byte_offset(t, s0), n_bytes);
            st->last_route     = st->adapter->route_only(h_buf.data(), v_mem, st->mem_count, st->pos_count);
            st->last_pos_prob  = st->last_route.pos_prob;
            st->last_null_prob = st->last_route.null_prob;
        } else {
            st->pending_deltas.resize((size_t) (s1 - s0));
            for (int64_t tok = s0; tok < s1; ++tok) {
                ggml_backend_tensor_get(t, h_buf.data(), st->token_byte_offset(t, tok), n_bytes);
                float p_pos = 0.0f, p_null = 1.0f;
                st->adapter->compute_delta(
                    h_buf.data(), v_mem, st->mem_count, st->pos_count, st->alpha_scale,
                    st->pending_deltas[(size_t) (tok - s0)], p_pos, p_null
                );
                if (tok == s0) {
                    st->last_pos_prob  = p_pos;
                    st->last_null_prob = p_null;
                }
            }
        }
        st->got_q = true;
    }

    if (is_inj && st->got_q && !st->did_inject) {
        std::vector<float> h_buf(n_elems);
        for (int64_t tok = s0; tok < s1; ++tok) {
            const size_t off = st->token_byte_offset(t, tok);
            ggml_backend_tensor_get(t, h_buf.data(), off, n_bytes);
            const auto & delta = st->pending_deltas[(size_t) (tok - s0)];
            for (size_t i = 0; i < n_elems; ++i) {
                h_buf[i] += delta[i];
            }
            ggml_backend_tensor_set(t, h_buf.data(), off, n_bytes);
        }
        st->did_inject = true;
    }

    return true;
}

static bool load_memories_qmlm(const std::string & path, uint32_t expected_dc, std::vector<float> & out_f32) {
    std::ifstream fh(path, std::ios::binary);
    if (!fh.is_open()) {
        fprintf(stderr, "qml-eval: unable to open memory file: %s\n", path.c_str());
        return false;
    }
    qmlm_header hdr{};
    fh.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (!fh || std::memcmp(hdr.magic, "QMLM", 4) != 0 || hdr.version != 1 || hdr.d_c != expected_dc) {
        fprintf(stderr, "qml-eval: invalid QMLM header in %s\n", path.c_str());
        return false;
    }
    const size_t total = (size_t) hdr.num_vectors * hdr.d_c;
    std::vector<ggml_fp16_t> buf(total);
    fh.read(reinterpret_cast<char *>(buf.data()), total * sizeof(ggml_fp16_t));
    out_f32.resize(total);
    for (size_t i = 0; i < total; ++i) {
        out_f32[i] = ggml_fp16_to_fp32(buf[i]);
    }
    return fh.good();
}

static bool load_eval_samples(const std::string & path, int32_t max_samples, std::vector<eval_sample> & out) {
    std::ifstream fh(path);
    if (!fh.is_open()) {
        fprintf(stderr, "qml-eval: unable to open eval samples: %s\n", path.c_str());
        return false;
    }
    std::string line;
    while (std::getline(fh, line)) {
        if (line.empty()) continue;
        json r = json::parse(line);
        eval_sample s;
        s.eval_index          = r.at("eval_index").get<uint32_t>();
        s.sample_id           = r.at("sample_id").get<std::string>();
        s.source              = r.value("source", "unknown");
        s.language            = r.value("language", "en");
        s.is_negative_control = r.value("is_negative_control", false);
        s.student_prompt      = r.at("student_prompt").get<std::string>();
        s.teacher_prompt      = r.at("teacher_prompt").get<std::string>();
        s.expected_answer     = r.at("expected_answer").get<std::string>();
        if (r.contains("candidate_facts") && r["candidate_facts"].is_array()) {
            for (const auto & cf : r["candidate_facts"]) {
                s.candidate_facts.push_back(cf.get<std::string>());
            }
        }
        s.memory_offset       = r.at("memory_offset").get<uint32_t>();
        s.memory_count        = r.at("memory_count").get<uint32_t>();
        s.positive_count      = r.at("positive_count").get<uint32_t>();
        out.push_back(std::move(s));
        if (max_samples > 0 && (int32_t) out.size() >= max_samples) break;
    }
    return !out.empty();
}

static double log_prob_of_token(const float * logits, int32_t n_vocab, llama_token target) {
    float max_v = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    double sum_exp = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp((double) (logits[i] - max_v));
    }
    return (double) (logits[target] - max_v) - std::log(sum_exp);
}

static std::string to_lower_ascii(const std::string & s) {
    std::string out = s;
    for (char & c : out) c = (char) std::tolower((unsigned char) c);
    return out;
}

static std::string build_facts_prefix(const std::vector<std::string> & facts) {
    std::string out = "Context Memory:\n";
    for (const auto & f : facts) {
        out += "- " + f + "\n";
    }
    out += "\n";
    return out;
}

struct mode_agg {
    int count = 0;
    double sum_nll = 0.0;
    double sum_first_nll = 0.0;
    double sum_prompt_tokens = 0.0;
    double sum_total_ctx_tokens = 0.0;
    double sum_ms = 0.0;
    double sum_pos_prob = 0.0;
    double sum_null_prob = 0.0;
    double sum_selected_packages = 0.0;
    int greedy_matches = 0;
    int triggered_count = 0;
    int top1_hits = 0;
    int any_pos_hits = 0;
    int full_pos_recalls = 0;
    int multi_pkg_triggers = 0;

    json to_json() const {
        const double denom = std::max(1, count);
        return json{
            {"count", count},
            {"mean_answer_nll", sum_nll / denom},
            {"mean_first_tok_nll", sum_first_nll / denom},
            {"mean_prefill_tokens", sum_prompt_tokens / denom},
            {"mean_total_context_tokens", sum_total_ctx_tokens / denom},
            {"mean_latency_ms", sum_ms / denom},
            {"mean_attn_pos_prob", sum_pos_prob / denom},
            {"mean_null_prob", sum_null_prob / denom},
            {"mean_selected_packages", sum_selected_packages / denom},
            {"greedy_match_rate", (double) greedy_matches / denom},
            {"trigger_rate", (double) triggered_count / denom},
            {"top1_hit_rate", (double) top1_hits / denom},
            {"any_pos_hit_rate", (double) any_pos_hits / denom},
            {"full_pos_recall_rate", (double) full_pos_recalls / denom},
            {"multi_pkg_trigger_rate", (double) multi_pkg_triggers / denom},
        };
    }
};

struct score_result {
    bool ok = false;
    double mean_nll = 0.0;
    double first_nll = 0.0;
    int prefill_tokens = 0;
    int total_ctx_tokens = 0;
    double elapsed_ms = 0.0;
    float pos_prob = 0.0f;
    float null_prob = 1.0f;
    route_output route;
    bool greedy_match = false;
    std::string generated;
};

struct cached_kv_prefix {
    int32_t n_tokens = 0;
    std::vector<uint8_t> state_blob;
    bool valid = false;
};

static score_result evaluate_single(
    llama_context * ctx,
    const llama_vocab * vocab,
    int32_t n_vocab,
    bool add_bos,
    size_t max_tokens,
    inject_state & st,
    const std::string & prompt,
    const std::string & answer,
    uint32_t mem_offset,
    uint32_t mem_count,
    uint32_t pos_count,
    bool do_inject,
    bool route_only,
    bool inject_all_answer_tokens,
    float alpha_scale,
    int32_t gen_tokens
) {
    score_result res;
    std::vector<llama_token> p_toks = common_tokenize(ctx, prompt, add_bos, true);
    std::vector<llama_token> a_toks = common_tokenize(ctx, " " + answer, false, true);
    if (p_toks.empty() || a_toks.empty()) return res;
    if (p_toks.size() + a_toks.size() > max_tokens) {
        const size_t keep_p = max_tokens > a_toks.size() + 8 ? max_tokens - a_toks.size() : 8;
        if (p_toks.size() > keep_p) {
            p_toks.erase(p_toks.begin(), p_toks.begin() + (p_toks.size() - keep_p));
        }
    }
    res.prefill_tokens   = (int) p_toks.size();
    res.total_ctx_tokens = (int) p_toks.size();

    std::vector<llama_token> full_toks = p_toks;
    full_toks.insert(full_toks.end(), a_toks.begin(), a_toks.end());

    const int64_t P = (int64_t) p_toks.size();
    const int64_t A = (int64_t) a_toks.size();
    const int64_t inj_end = (inject_all_answer_tokens && !route_only) ? (P + A) : P;

    llama_batch batch = llama_batch_init((int32_t) full_toks.size(), 0, 1);
    for (int32_t i = 0; i < (int32_t) full_toks.size(); ++i) {
        const bool need_logit = (i >= P - 1) && (i < P + A - 1);
        common_batch_add(batch, full_toks[i], i, {0}, need_logit);
    }

    const auto t0 = std::chrono::steady_clock::now();
    llama_memory_clear(llama_get_memory(ctx), true);
    st.configure_pass((int64_t) full_toks.size(), P - 1, inj_end,
                      mem_offset, mem_count, pos_count, do_inject || route_only, alpha_scale, route_only);
    const int rc = llama_decode(ctx, batch);
    const auto t1 = std::chrono::steady_clock::now();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.pos_prob   = st.last_pos_prob;
    res.null_prob  = st.last_null_prob;
    res.route      = st.last_route;

    if (rc == 0) {
        double sum_nll = 0.0;
        for (int64_t j = 0; j < A; ++j) {
            const float * logits = llama_get_logits_ith(ctx, (int32_t) (P - 1 + j));
            const double nll = -log_prob_of_token(logits, n_vocab, a_toks[(size_t) j]);
            if (j == 0) res.first_nll = nll;
            sum_nll += nll;
        }
        res.mean_nll = sum_nll / (double) A;
        res.ok = true;
    }
    llama_batch_free(batch);

    if (res.ok && gen_tokens > 0) {
        llama_memory_clear(llama_get_memory(ctx), true);
        st.configure_pass(P, P - 1, P, mem_offset, mem_count, pos_count, do_inject, alpha_scale, false);
        common_batch pb = common_batch_get_one(ctx, p_toks);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, pb.get()) == 0) {
            int32_t cur_pos = (int32_t) P;
            std::string gen;
            for (int32_t step = 0; step < gen_tokens; ++step) {
                const float * logits = llama_get_logits_ith(ctx, -1);
                llama_token best_tok = 0;
                float best_val = logits[0];
                for (int32_t v = 1; v < n_vocab; ++v) {
                    if (logits[v] > best_val) { best_val = logits[v]; best_tok = v; }
                }
                if (llama_vocab_is_eog(vocab, best_tok)) break;
                gen += common_token_to_piece(ctx, best_tok);
                if (gen.find('\n') != std::string::npos) break;

                llama_batch db = llama_batch_init(1, 0, 1);
                common_batch_add(db, best_tok, cur_pos++, {0}, true);
                st.configure_pass(1, 0, inject_all_answer_tokens ? 1 : 0,
                                  mem_offset, mem_count, pos_count,
                                  do_inject && inject_all_answer_tokens, alpha_scale, false);
                const int drc = llama_decode(ctx, db);
                llama_batch_free(db);
                if (drc != 0) break;
            }
            res.generated = gen;
            const std::string ans_low = to_lower_ascii(answer);
            const std::string gen_low = to_lower_ascii(gen);
            res.greedy_match = !ans_low.empty() && gen_low.find(ans_low) != std::string::npos;
        }
    }
    return res;
}

// Stage 2 KV-State Restore evaluation: restores pre-computed KV/recurrent state of a single fact,
// then prefills ONLY the short student query tokens starting at pos = prefix.n_tokens.
static score_result evaluate_with_kv_prefix(
    llama_context * ctx,
    const llama_vocab * vocab,
    int32_t n_vocab,
    bool add_bos,
    size_t max_tokens,
    inject_state & st,
    const std::string & fact_text,
    const std::string & student_prompt,
    const std::string & answer,
    int32_t gen_tokens,
    std::unordered_map<std::string, cached_kv_prefix> & kv_cache,
    int & kv_restores_ok,
    int & kv_restores_fallback,
    double & sum_kv_restore_ms,
    double & sum_kv_blob_mb
) {
    // 1. Build cached KV/recurrent state for this fact once (offline cartridge write-time cost)
    auto it = kv_cache.find(fact_text);
    if (it == kv_cache.end()) {
        cached_kv_prefix entry;
        const std::string prefix_str = build_facts_prefix({fact_text});
        std::vector<llama_token> pref_toks = common_tokenize(ctx, prefix_str, add_bos, true);
        if (!pref_toks.empty() && pref_toks.size() < max_tokens / 2) {
            st.configure_pass(0, 0, 0, 0, 0, 0, false, 0.0f, false);
            llama_memory_clear(llama_get_memory(ctx), true);
            common_batch pb = common_batch_get_one(ctx, pref_toks);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, pb.get()) == 0) {
                const size_t sz = llama_state_seq_get_size(ctx, 0);
                if (sz > 0) {
                    entry.state_blob.resize(sz);
                    const size_t got = llama_state_seq_get_data(ctx, entry.state_blob.data(), sz, 0);
                    if (got > 0) {
                        entry.state_blob.resize(got);
                        entry.n_tokens = (int32_t) pref_toks.size();
                        entry.valid = true;
                    }
                }
            }
        }
        it = kv_cache.emplace(fact_text, std::move(entry)).first;
    }

    const cached_kv_prefix & cached = it->second;
    if (!cached.valid) {
        kv_restores_fallback++;
        const std::string full_prompt = build_facts_prefix({fact_text}) + student_prompt;
        return evaluate_single(ctx, vocab, n_vocab, add_bos, max_tokens, st,
                               full_prompt, answer, 0, 0, 0, false, false, false, 0.0f, gen_tokens);
    }

    score_result res;
    std::vector<llama_token> q_toks = common_tokenize(ctx, student_prompt, false, true);
    std::vector<llama_token> a_toks = common_tokenize(ctx, " " + answer, false, true);
    if (q_toks.empty() || a_toks.empty() || (size_t) cached.n_tokens + q_toks.size() + a_toks.size() > max_tokens) {
        kv_restores_fallback++;
        const std::string full_prompt = build_facts_prefix({fact_text}) + student_prompt;
        return evaluate_single(ctx, vocab, n_vocab, add_bos, max_tokens, st,
                               full_prompt, answer, 0, 0, 0, false, false, false, 0.0f, gen_tokens);
    }

    res.prefill_tokens   = (int) q_toks.size(); // Zero prefill compute for the cached memory fact!
    res.total_ctx_tokens = cached.n_tokens + (int) q_toks.size();

    std::vector<llama_token> cont_toks = q_toks;
    cont_toks.insert(cont_toks.end(), a_toks.begin(), a_toks.end());
    const int32_t Q = (int32_t) q_toks.size();
    const int32_t A = (int32_t) a_toks.size();

    llama_batch batch = llama_batch_init((int32_t) cont_toks.size(), 0, 1);
    for (int32_t i = 0; i < (int32_t) cont_toks.size(); ++i) {
        const bool need_logit = (i >= Q - 1) && (i < Q + A - 1);
        common_batch_add(batch, cont_toks[i], cached.n_tokens + i, {0}, need_logit);
    }

    const auto t0 = std::chrono::steady_clock::now();
    llama_memory_clear(llama_get_memory(ctx), true);
    const size_t restored = llama_state_seq_set_data(ctx, cached.state_blob.data(), cached.state_blob.size(), 0);
    const auto t_restore = std::chrono::steady_clock::now();
    if (restored == 0) {
        llama_batch_free(batch);
        kv_restores_fallback++;
        const std::string full_prompt = build_facts_prefix({fact_text}) + student_prompt;
        return evaluate_single(ctx, vocab, n_vocab, add_bos, max_tokens, st,
                               full_prompt, answer, 0, 0, 0, false, false, false, 0.0f, gen_tokens);
    }

    st.configure_pass(0, 0, 0, 0, 0, 0, false, 0.0f, false);
    const int rc = llama_decode(ctx, batch);
    const auto t1 = std::chrono::steady_clock::now();

    if (rc != 0) {
        llama_batch_free(batch);
        kv_restores_fallback++;
        const std::string full_prompt = build_facts_prefix({fact_text}) + student_prompt;
        return evaluate_single(ctx, vocab, n_vocab, add_bos, max_tokens, st,
                               full_prompt, answer, 0, 0, 0, false, false, false, 0.0f, gen_tokens);
    }

    kv_restores_ok++;
    sum_kv_restore_ms += std::chrono::duration<double, std::milli>(t_restore - t0).count();
    sum_kv_blob_mb    += (double) cached.state_blob.size() / (1024.0 * 1024.0);
    res.elapsed_ms     = std::chrono::duration<double, std::milli>(t1 - t0).count();

    double sum_nll = 0.0;
    for (int32_t j = 0; j < A; ++j) {
        const float * logits = llama_get_logits_ith(ctx, Q - 1 + j);
        const double nll = -log_prob_of_token(logits, n_vocab, a_toks[(size_t) j]);
        if (j == 0) res.first_nll = nll;
        sum_nll += nll;
    }
    res.mean_nll = sum_nll / (double) A;
    res.ok = true;
    llama_batch_free(batch);

    if (gen_tokens > 0) {
        llama_memory_clear(llama_get_memory(ctx), true);
        if (llama_state_seq_set_data(ctx, cached.state_blob.data(), cached.state_blob.size(), 0) > 0) {
            llama_batch qb = llama_batch_init(Q, 0, 1);
            for (int32_t i = 0; i < Q; ++i) {
                common_batch_add(qb, q_toks[i], cached.n_tokens + i, {0}, i == Q - 1);
            }
            if (llama_decode(ctx, qb) == 0) {
                int32_t cur_pos = cached.n_tokens + Q;
                std::string gen;
                for (int32_t step = 0; step < gen_tokens; ++step) {
                    const float * logits = llama_get_logits_ith(ctx, -1);
                    llama_token best_tok = 0;
                    float best_val = logits[0];
                    for (int32_t v = 1; v < n_vocab; ++v) {
                        if (logits[v] > best_val) { best_val = logits[v]; best_tok = v; }
                    }
                    if (llama_vocab_is_eog(vocab, best_tok)) break;
                    gen += common_token_to_piece(ctx, best_tok);
                    if (gen.find('\n') != std::string::npos) break;
                    llama_batch db = llama_batch_init(1, 0, 1);
                    common_batch_add(db, best_tok, cur_pos++, {0}, true);
                    const int drc = llama_decode(ctx, db);
                    llama_batch_free(db);
                    if (drc != 0) break;
                }
                res.generated = gen;
                const std::string ans_low = to_lower_ascii(answer);
                const std::string gen_low = to_lower_ascii(gen);
                res.greedy_match = !ans_low.empty() && gen_low.find(ans_low) != std::string::npos;
            }
            llama_batch_free(qb);
        }
    }
    return res;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string adapter_path;
    std::string samples_path;
    std::string mems_path;
    std::string report_path;
    std::string dump_preds_path;
    std::string query_tensor = "l_out-5";
    std::string inj_tensor   = "l_out-5";
    float alpha_scale        = 1.0f;
    float null_threshold     = 0.5f;
    float slot_threshold     = 0.12f;
    int32_t top_m            = 1;
    int32_t max_samples      = -1;
    int32_t gen_tokens       = 12;
    bool inject_all_answer   = true;
    bool hybrid_mode         = false;

    std::vector<char *> llama_argv;
    llama_argv.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const std::string & flag) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "qml-eval: missing value for %s\n", flag.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--qml-adapter") adapter_path = need_val(arg);
        else if (arg == "--qml-eval-samples") samples_path = need_val(arg);
        else if (arg == "--qml-eval-mems") mems_path = need_val(arg);
        else if (arg == "--qml-report-out") report_path = need_val(arg);
        else if (arg == "--qml-dump-predictions") dump_preds_path = need_val(arg);
        else if (arg == "--qml-query-tensor") query_tensor = need_val(arg);
        else if (arg == "--qml-inj-tensor") inj_tensor = need_val(arg);
        else if (arg == "--qml-alpha-scale") alpha_scale = std::stof(need_val(arg));
        else if (arg == "--qml-null-threshold") null_threshold = std::stof(need_val(arg));
        else if (arg == "--qml-slot-threshold") slot_threshold = std::stof(need_val(arg));
        else if (arg == "--qml-top-m") top_m = std::max(1, std::stoi(need_val(arg)));
        else if (arg == "--qml-max-samples") max_samples = std::stoi(need_val(arg));
        else if (arg == "--qml-gen-tokens") gen_tokens = std::stoi(need_val(arg));
        else if (arg == "--qml-boundary-only") inject_all_answer = false;
        else if (arg == "--qml-hybrid") hybrid_mode = true;
        else llama_argv.push_back(argv[i]);
    }

    if (adapter_path.empty() || samples_path.empty() || mems_path.empty()) {
        fprintf(stderr, "Usage: %s [llama args] --qml-adapter <a.qmlw> --qml-eval-samples <s.jsonl> --qml-eval-mems <m.qmlm> [--qml-hybrid] [--qml-report-out <r.json>]\n", argv[0]);
        return 1;
    }

    qml_adapter adapter;
    if (!adapter.load(adapter_path)) return 1;

    std::vector<float> mem_bank;
    if (!load_memories_qmlm(mems_path, adapter.hdr.d_c, mem_bank)) return 1;

    std::vector<eval_sample> samples;
    if (!load_eval_samples(samples_path, max_samples, samples)) return 1;

    common_params params;
    common_init();
    if (!common_params_parse((int) llama_argv.size(), llama_argv.data(), params, LLAMA_EXAMPLE_COMMON, nullptr)) {
        return 1;
    }

    inject_state st;
    st.adapter      = &adapter;
    st.mem_bank     = mem_bank.data();
    st.query_tensor = query_tensor;
    st.inj_tensor   = inj_tensor;
    st.d_model      = adapter.hdr.d_model;
    st.num_branches = adapter.hdr.num_branches;

    params.cb_eval           = cb_eval_inject;
    params.cb_eval_user_data = &st;
    params.warmup            = false;

    llama_backend_init();
    llama_numa_init(params.numa);

    auto llama_init = common_init_from_params(params);
    auto * model    = llama_init->model();
    auto * ctx      = llama_init->context();
    if (!model || !ctx) {
        llama_backend_free();
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    const size_t max_tokens = (size_t) std::max<int32_t>(64, std::min<int32_t>(params.n_batch, params.n_ctx) - 4);

    auto accum = [](mode_agg & agg, const score_result & r,
                    bool triggered = false, bool top1_hit = false,
                    int n_selected = 0, bool any_pos_hit = false, bool full_pos_recall = false) {
        agg.count++;
        agg.sum_nll               += r.mean_nll;
        agg.sum_first_nll         += r.first_nll;
        agg.sum_prompt_tokens     += r.prefill_tokens;
        agg.sum_total_ctx_tokens  += r.total_ctx_tokens;
        agg.sum_ms                += r.elapsed_ms;
        agg.sum_pos_prob          += r.pos_prob;
        agg.sum_null_prob         += r.null_prob;
        agg.sum_selected_packages += (double) n_selected;
        if (r.greedy_match) agg.greedy_matches++;
        if (triggered) agg.triggered_count++;
        if (top1_hit) agg.top1_hits++;
        if (any_pos_hit) agg.any_pos_hits++;
        if (full_pos_recall) agg.full_pos_recalls++;
        if (n_selected >= 2) agg.multi_pkg_triggers++;
    };

    if (hybrid_mode) {
        mode_agg pos_nomem, pos_rag5, pos_oracle, pos_hybrid;
        mode_agg neg_nomem, neg_rag5, neg_hybrid;
        std::unordered_map<std::string, cached_kv_prefix> kv_cache;
        int kv_restores_ok = 0, kv_restores_fallback = 0;
        double sum_kv_restore_ms = 0.0, sum_kv_blob_mb = 0.0;
        std::ofstream dump_fh;
        if (!dump_preds_path.empty()) {
            dump_fh.open(dump_preds_path);
        }

        printf("qml-eval [HYBRID TRIGGERED KV]: evaluating %zu unseen test samples (q=%s, null_thr=%.2f, top_m=%d, slot_thr=%.2f)\n",
            samples.size(), query_tensor.c_str(), null_threshold, top_m, slot_threshold);
        fflush(stdout);

        for (size_t i = 0; i < samples.size(); ++i) {
            const auto & s = samples[i];

            // 1. Student baseline + Stage 1 blind latent routing captured in the SAME forward pass!
            score_result r_nomem = evaluate_single(
                ctx, vocab, n_vocab, add_bos, max_tokens, st,
                s.student_prompt, s.expected_answer,
                s.memory_offset, s.memory_count, s.positive_count,
                false, true, false, 0.0f, gen_tokens
            );
            if (!r_nomem.ok) continue;

            // 2. Naive All-Candidates RAG baseline (all candidate_facts dumped into prompt)
            const std::string rag5_prompt = s.candidate_facts.empty()
                ? s.student_prompt
                : (build_facts_prefix(s.candidate_facts) + s.student_prompt);
            score_result r_rag5 = evaluate_single(
                ctx, vocab, n_vocab, add_bos, max_tokens, st,
                rag5_prompt, s.expected_answer,
                0, 0, 0, false, false, false, 0.0f, gen_tokens
            );
            if (!r_rag5.ok) continue;

            // 3. Stage 2 Hybrid Triggered: adaptive 0..top_m blind package selection
            const bool triggered = r_nomem.route.valid && (r_nomem.route.null_prob < null_threshold)
                && (r_nomem.route.best_slot < s.candidate_facts.size());

            std::vector<uint32_t> selected_slots;
            if (triggered) {
                std::vector<std::pair<float, uint32_t>> ranked;
                const size_t n_cand = std::min(r_nomem.route.slot_probs.size(), s.candidate_facts.size());
                ranked.reserve(n_cand);
                for (size_t k = 0; k < n_cand; ++k) {
                    ranked.emplace_back(r_nomem.route.slot_probs[k], (uint32_t) k);
                }
                std::sort(ranked.begin(), ranked.end(), [](const auto & a, const auto & b) {
                    return a.first > b.first;
                });
                if (!ranked.empty()) {
                    selected_slots.push_back(ranked[0].second);
                    const float top1_p = ranked[0].first;
                    for (size_t r = 1; r < ranked.size() && (int32_t) selected_slots.size() < top_m; ++r) {
                        const float p = ranked[r].first;
                        if (p >= slot_threshold && (p >= top1_p * 0.25f || p > r_nomem.route.null_prob)) {
                            selected_slots.push_back(ranked[r].second);
                        }
                    }
                }
            }

            const bool top1_hit = triggered && (!s.is_negative_control) && (r_nomem.route.best_slot < s.positive_count);
            uint32_t pos_captured = 0;
            for (uint32_t sl : selected_slots) {
                if (sl < s.positive_count) pos_captured++;
            }
            const bool any_pos_hit = (!s.is_negative_control) && (pos_captured > 0);
            const bool full_pos_recall = (!s.is_negative_control) && (s.positive_count > 0) && (pos_captured >= s.positive_count);

            score_result r_hybrid = r_nomem;
            if (selected_slots.size() == 1) {
                const std::string & chosen_fact = s.candidate_facts[selected_slots[0]];
                r_hybrid = evaluate_with_kv_prefix(
                    ctx, vocab, n_vocab, add_bos, max_tokens, st,
                    chosen_fact, s.student_prompt, s.expected_answer, gen_tokens,
                    kv_cache, kv_restores_ok, kv_restores_fallback, sum_kv_restore_ms, sum_kv_blob_mb
                );
                r_hybrid.pos_prob  = r_nomem.pos_prob;
                r_hybrid.null_prob = r_nomem.null_prob;
            } else if (selected_slots.size() >= 2) {
                std::vector<std::string> chosen_facts;
                chosen_facts.reserve(selected_slots.size());
                for (uint32_t sl : selected_slots) {
                    chosen_facts.push_back(s.candidate_facts[sl]);
                }
                const std::string multi_prompt = build_facts_prefix(chosen_facts) + s.student_prompt;
                r_hybrid = evaluate_single(
                    ctx, vocab, n_vocab, add_bos, max_tokens, st,
                    multi_prompt, s.expected_answer,
                    0, 0, 0, false, false, false, 0.0f, gen_tokens
                );
                r_hybrid.pos_prob  = r_nomem.pos_prob;
                r_hybrid.null_prob = r_nomem.null_prob;
            }
            if (!r_hybrid.ok) continue;

            score_result r_oracle;
            if (s.is_negative_control) {
                accum(neg_nomem, r_nomem);
                accum(neg_rag5, r_rag5);
                accum(neg_hybrid, r_hybrid, triggered, false, (int) selected_slots.size(), false, false);
            } else {
                r_oracle = evaluate_single(
                    ctx, vocab, n_vocab, add_bos, max_tokens, st,
                    s.teacher_prompt, s.expected_answer,
                    0, 0, 0, false, false, false, 0.0f, gen_tokens
                );
                if (!r_oracle.ok) continue;
                accum(pos_nomem, r_nomem);
                accum(pos_rag5, r_rag5);
                accum(pos_oracle, r_oracle);
                accum(pos_hybrid, r_hybrid, triggered, top1_hit, (int) selected_slots.size(), any_pos_hit, full_pos_recall);
            }

            if (dump_fh.is_open()) {
                json pred = {
                    {"sample_id", s.sample_id},
                    {"source", s.source},
                    {"is_negative_control", s.is_negative_control},
                    {"expected_answer", s.expected_answer},
                    {"positive_count", s.positive_count},
                    {"memory_count", s.memory_count},
                    {"triggered", triggered},
                    {"null_prob", r_nomem.route.null_prob},
                    {"pos_prob", r_nomem.route.pos_prob},
                    {"selected_slots", selected_slots},
                    {"slot_probs", r_nomem.route.slot_probs},
                    {"top1_hit", top1_hit},
                    {"any_pos_hit", any_pos_hit},
                    {"full_pos_recall", full_pos_recall},
                    {"nll_nomem", r_nomem.mean_nll},
                    {"nll_rag_all", r_rag5.mean_nll},
                    {"nll_hybrid", r_hybrid.mean_nll},
                    {"nll_oracle", r_oracle.ok ? r_oracle.mean_nll : -1.0},
                    {"ctx_tokens_rag_all", r_rag5.total_ctx_tokens},
                    {"ctx_tokens_hybrid", r_hybrid.total_ctx_tokens},
                    {"prefill_tokens_hybrid", r_hybrid.prefill_tokens},
                    {"generated_nomem", r_nomem.generated},
                    {"generated_rag_all", r_rag5.generated},
                    {"generated_hybrid", r_hybrid.generated},
                    {"generated_oracle", r_oracle.ok ? r_oracle.generated : ""},
                    {"greedy_match_nomem", r_nomem.greedy_match},
                    {"greedy_match_hybrid", r_hybrid.greedy_match},
                    {"greedy_match_oracle", r_oracle.ok ? r_oracle.greedy_match : false},
                };
                dump_fh << pred.dump() << "\n";
                dump_fh.flush();
            }

            if ((i + 1) % 10 == 0 || (i + 1) == samples.size()) {
                printf("qml-eval [HYBRID]: %zu/%zu | pos NLL: nomem=%.3f hybrid=%.3f rag_all=%.3f oracle=%.3f | top1=%.1f%% any=%.1f%% | kv_ok=%d/%d\n",
                    i + 1, samples.size(),
                    pos_nomem.sum_nll / std::max(1, pos_nomem.count),
                    pos_hybrid.sum_nll / std::max(1, pos_hybrid.count),
                    pos_rag5.sum_nll / std::max(1, pos_rag5.count),
                    pos_oracle.sum_nll / std::max(1, pos_oracle.count),
                    100.0 * (double) pos_hybrid.top1_hits / std::max(1, pos_hybrid.count),
                    100.0 * (double) pos_hybrid.any_pos_hits / std::max(1, pos_hybrid.count),
                    kv_restores_ok, kv_restores_ok + kv_restores_fallback);
                fflush(stdout);
            }
        }

        const double p_nomem  = pos_nomem.sum_nll / std::max(1, pos_nomem.count);
        const double p_oracle = pos_oracle.sum_nll / std::max(1, pos_oracle.count);
        const double p_rag5   = pos_rag5.sum_nll / std::max(1, pos_rag5.count);
        const double p_hybrid = pos_hybrid.sum_nll / std::max(1, pos_hybrid.count);
        const double rec_oracle = (p_nomem - p_oracle) > 1e-6 ? ((p_nomem - p_hybrid) / (p_nomem - p_oracle)) * 100.0 : 0.0;
        const double rec_rag5   = (p_nomem - p_rag5) > 1e-6 ? ((p_nomem - p_hybrid) / (p_nomem - p_rag5)) * 100.0 : 0.0;
        const double rag5_ctx   = pos_rag5.sum_total_ctx_tokens / std::max(1, pos_rag5.count);
        const double hyb_ctx    = pos_hybrid.sum_total_ctx_tokens / std::max(1, pos_hybrid.count);
        const double hyb_pref   = pos_hybrid.sum_prompt_tokens / std::max(1, pos_hybrid.count);

        json report = {
            {"mode", "hybrid_triggered_kv"},
            {"adapter_path", adapter_path},
            {"query_tensor", query_tensor},
            {"null_threshold", null_threshold},
            {"top_m", top_m},
            {"slot_threshold", slot_threshold},
            {"kv_state_stats", {
                {"restores_ok", kv_restores_ok},
                {"restores_fallback", kv_restores_fallback},
                {"mean_kv_restore_ms", sum_kv_restore_ms / std::max(1, kv_restores_ok)},
                {"mean_kv_blob_mb", sum_kv_blob_mb / std::max(1, kv_restores_ok)},
                {"unique_facts_cached", (int) kv_cache.size()},
            }},
            {"summary_gains", {
                {"nll_recovery_vs_oracle_pct", rec_oracle},
                {"nll_recovery_vs_rag5_pct", rec_rag5},
                {"context_token_reduction_vs_rag5_pct", rag5_ctx > 0 ? ((rag5_ctx - hyb_ctx) / rag5_ctx) * 100.0 : 0.0},
                {"prefill_token_reduction_vs_rag5_pct", rag5_ctx > 0 ? ((rag5_ctx - hyb_pref) / rag5_ctx) * 100.0 : 0.0},
            }},
            {"positive", {
                {"no_memory", pos_nomem.to_json()},
                {"rag_top5", pos_rag5.to_json()},
                {"rag_oracle", pos_oracle.to_json()},
                {"hybrid_triggered", pos_hybrid.to_json()},
            }},
            {"negative_controls", {
                {"no_memory", neg_nomem.to_json()},
                {"rag_top5", neg_rag5.to_json()},
                {"hybrid_triggered", neg_hybrid.to_json()},
            }},
        };

        printf("\n=== QML HYBRID TRIGGERED KV BENCHMARK ===\n%s\n", report.dump(2).c_str());
        if (!report_path.empty()) {
            std::ofstream rf(report_path);
            rf << report.dump(2) << "\n";
        }
        llama_backend_free();
        return 0;
    }

    // Legacy single-vector latent injection mode
    double sanity_logit_diff = 0.0;
    {
        const auto & s0 = samples[0];
        std::vector<llama_token> p_toks = common_tokenize(ctx, s0.student_prompt, add_bos, true);
        const int64_t P = (int64_t) p_toks.size();
        llama_memory_clear(llama_get_memory(ctx), true);
        st.configure_pass(P, P - 1, P, s0.memory_offset, s0.memory_count, s0.positive_count, false, 0.0f);
        common_batch b0 = common_batch_get_one(ctx, p_toks);
        llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b0.get());
        std::vector<float> logits_base(llama_get_logits_ith(ctx, -1), llama_get_logits_ith(ctx, -1) + n_vocab);

        llama_memory_clear(llama_get_memory(ctx), true);
        st.configure_pass(P, P - 1, P, s0.memory_offset, s0.memory_count, s0.positive_count, true, alpha_scale);
        common_batch b1 = common_batch_get_one(ctx, p_toks);
        llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b1.get());
        const float * logits_inj = llama_get_logits_ith(ctx, -1);
        double sq = 0.0;
        for (int32_t v = 0; v < n_vocab; ++v) {
            double d = (double) logits_inj[v] - (double) logits_base[v];
            sq += d * d;
        }
        sanity_logit_diff = std::sqrt(sq);
    }

    mode_agg pos_nomem, pos_rag, pos_latent;
    mode_agg neg_nomem, neg_latent;
    for (size_t i = 0; i < samples.size(); ++i) {
        const auto & s = samples[i];
        score_result r_nomem = evaluate_single(
            ctx, vocab, n_vocab, add_bos, max_tokens, st,
            s.student_prompt, s.expected_answer,
            s.memory_offset, s.memory_count, s.positive_count,
            false, false, inject_all_answer, 0.0f, gen_tokens
        );
        score_result r_latent = evaluate_single(
            ctx, vocab, n_vocab, add_bos, max_tokens, st,
            s.student_prompt, s.expected_answer,
            s.memory_offset, s.memory_count, s.positive_count,
            true, false, inject_all_answer, alpha_scale, gen_tokens
        );
        if (!r_nomem.ok || !r_latent.ok) continue;
        if (s.is_negative_control) {
            accum(neg_nomem, r_nomem);
            accum(neg_latent, r_latent);
        } else {
            score_result r_rag = evaluate_single(
                ctx, vocab, n_vocab, add_bos, max_tokens, st,
                s.teacher_prompt, s.expected_answer,
                s.memory_offset, s.memory_count, s.positive_count,
                false, false, inject_all_answer, 0.0f, gen_tokens
            );
            if (!r_rag.ok) continue;
            accum(pos_nomem, r_nomem);
            accum(pos_rag, r_rag);
            accum(pos_latent, r_latent);
        }
    }

    const double p_nomem  = pos_nomem.sum_nll / std::max(1, pos_nomem.count);
    const double p_rag    = pos_rag.sum_nll / std::max(1, pos_rag.count);
    const double p_latent = pos_latent.sum_nll / std::max(1, pos_latent.count);
    const double nll_recovery = (p_nomem - p_rag) > 1e-6 ? ((p_nomem - p_latent) / (p_nomem - p_rag)) * 100.0 : 0.0;

    json report = {
        {"mode", "single_vector_latent"},
        {"adapter_path", adapter_path},
        {"query_tensor", query_tensor},
        {"inj_tensor", inj_tensor},
        {"sanity_logit_l2_diff", sanity_logit_diff},
        {"positive_nll_recovery_pct", nll_recovery},
        {"positive", {
            {"no_memory", pos_nomem.to_json()},
            {"rag_text", pos_rag.to_json()},
            {"latent_injection", pos_latent.to_json()},
        }},
        {"negative_controls", {
            {"no_memory", neg_nomem.to_json()},
            {"latent_injection", neg_latent.to_json()},
        }},
    };

    printf("\n=== QML LIVE EVALUATION SUMMARY ===\n%s\n", report.dump(2).c_str());
    if (!report_path.empty()) {
        std::ofstream rf(report_path);
        rf << report.dump(2) << "\n";
    }
    llama_backend_free();
    return 0;
}
