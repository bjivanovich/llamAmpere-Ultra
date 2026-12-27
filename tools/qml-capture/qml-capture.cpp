// Qwen-Memory-Lab (QML) activation capture tool for llamAmpere-Ultra.
// Runs Teacher/Student prompt prefills on quantized GGUF models (qwen35, qwen4exp, inkling2_loop)
// and streams last-token intermediate hidden states (h_Lq, h_Linj) into QMLA v1 binary format.

#include "ggml.h"
#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using json = nlohmann::json;

#pragma pack(push, 1)
struct qmla_header {
    char     magic[4];
    uint32_t version;
    uint32_t num_records;
    uint32_t d_model;
    uint32_t num_branches;
    int32_t  query_layer;
    int32_t  injection_layer;
    int32_t  logical_query_slot;
    int32_t  logical_injection_slot;
    int32_t  loop_pass;
};

struct qmla_record_header {
    uint32_t sample_index;
    uint32_t role_flag; // 0 = student, 1 = teacher
};
#pragma pack(pop)

struct qml_options {
    std::string prompts_path;
    std::string out_path;
    std::string query_tensor = "l_out-5";
    std::string inj_tensor   = "l_out-5";
    int32_t query_layer      = 5;
    int32_t inj_layer        = 5;
    int32_t logical_q        = 5;
    int32_t logical_inj      = 5;
    int32_t loop_pass        = -1;
    uint32_t num_branches    = 1;
    int32_t max_records      = -1;
    bool list_tensors        = false;
};

struct prompt_entry {
    uint32_t sample_index = 0;
    uint32_t role_flag    = 0;
    std::string sample_id;
    std::string prompt;
};

struct capture_state {
    std::string query_tensor;
    std::string inj_tensor;
    uint32_t d_model      = 0;
    uint32_t num_branches = 1;
    int64_t  n_tokens     = 0;
    bool list_tensors     = false;

    bool got_q   = false;
    bool got_inj = false;
    std::vector<float>        tmp_f32;
    std::vector<ggml_fp16_t>  h_Lq;
    std::vector<ggml_fp16_t>  h_Linj;

    void reset_for_prompt(int64_t prompt_tokens) {
        n_tokens = prompt_tokens;
        got_q    = false;
        got_inj  = false;
    }

    bool extract_last_token(const struct ggml_tensor * t, std::vector<ggml_fp16_t> & dst) {
        const size_t n_elems = (size_t) d_model * (size_t) num_branches;
        if (t->ne[0] != (int64_t) d_model) {
            return false;
        }

        size_t byte_offset = 0;
        if (num_branches == 1) {
            if (t->ne[1] != n_tokens || t->ne[1] <= 0) {
                return false;
            }
            byte_offset = (size_t) (t->ne[1] - 1) * t->nb[1];
        } else {
            if (t->ne[1] != (int64_t) num_branches || t->ne[2] != n_tokens || t->ne[2] <= 0) {
                return false;
            }
            byte_offset = (size_t) (t->ne[2] - 1) * t->nb[2];
        }

        dst.resize(n_elems);
        if (t->type == GGML_TYPE_F32) {
            tmp_f32.resize(n_elems);
            ggml_backend_tensor_get(t, tmp_f32.data(), byte_offset, n_elems * sizeof(float));
            for (size_t i = 0; i < n_elems; ++i) {
                dst[i] = ggml_fp32_to_fp16(tmp_f32[i]);
            }
            return true;
        }
        if (t->type == GGML_TYPE_F16) {
            ggml_backend_tensor_get(t, dst.data(), byte_offset, n_elems * sizeof(ggml_fp16_t));
            return true;
        }
        fprintf(stderr, "qml-capture: unsupported tensor type %d on '%s'\n", (int) t->type, t->name);
        return false;
    }
};

static bool cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<capture_state *>(user_data);

    if (st->list_tensors) {
        const bool interesting =
            std::strncmp(t->name, "l_out", 5) == 0 ||
            std::strncmp(t->name, "hc_combine", 10) == 0;
        if (ask) {
            return interesting;
        }
        if (interesting) {
            printf("  tensor %-20s shape=[%lld, %lld, %lld, %lld] type=%s\n",
                t->name,
                (long long) t->ne[0], (long long) t->ne[1],
                (long long) t->ne[2], (long long) t->ne[3],
                ggml_type_name(t->type));
        }
        return true;
    }

    const bool is_q   = (st->query_tensor == t->name);
    const bool is_inj = (st->inj_tensor   == t->name);
    if (ask) {
        return is_q || is_inj;
    }

    if (is_q && !st->got_q) {
        if (st->extract_last_token(t, st->h_Lq)) {
            st->got_q = true;
            if (is_inj && !st->got_inj) {
                st->h_Linj = st->h_Lq;
                st->got_inj = true;
            }
        }
    } else if (is_inj && !st->got_inj) {
        if (st->extract_last_token(t, st->h_Linj)) {
            st->got_inj = true;
        }
    }

    return true;
}

static bool load_prompts_jsonl(const std::string & path, int32_t max_records, std::vector<prompt_entry> & out) {
    std::ifstream fh(path);
    if (!fh.is_open()) {
        fprintf(stderr, "qml-capture: unable to open prompts file: %s\n", path.c_str());
        return false;
    }
    std::string line;
    while (std::getline(fh, line)) {
        if (line.empty()) {
            continue;
        }
        json row = json::parse(line);
        prompt_entry e;
        e.sample_index = row.at("sample_index").get<uint32_t>();
        e.sample_id    = row.value("sample_id", "");
        const std::string role = row.at("role").get<std::string>();
        e.role_flag    = (role == "teacher") ? 1u : 0u;
        e.prompt       = row.at("prompt").get<std::string>();
        out.push_back(std::move(e));
        if (max_records > 0 && (int32_t) out.size() >= max_records) {
            break;
        }
    }
    return !out.empty();
}

static void print_usage(int, char ** argv) {
    printf("\nUsage: %s [standard llama.cpp args] --qml-prompts <file.jsonl> --qml-out <out.qmla>\n", argv[0]);
    printf("  --qml-query-tensor <name>   Tensor name for h_Lq   (default: l_out-5)\n");
    printf("  --qml-inj-tensor   <name>   Tensor name for h_Linj (default: l_out-5)\n");
    printf("  --qml-query-layer  <int>    Physical query layer index\n");
    printf("  --qml-inj-layer    <int>    Physical injection layer index\n");
    printf("  --qml-logical-q    <int>    Logical query slot index\n");
    printf("  --qml-logical-inj  <int>    Logical injection slot index\n");
    printf("  --qml-loop-pass    <int>    Loop pass index (-1 if non-looped)\n");
    printf("  --qml-branches     <int>    Residual branch count (1 or 4)\n");
    printf("  --qml-max-records  <int>    Optional cap on prompt entries\n");
    printf("  --qml-list-tensors          Run 1 short prefill and list l_out/hc_combine tensors\n\n");
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    qml_options opt;
    std::vector<char *> llama_argv;
    llama_argv.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const std::string & flag) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "qml-capture: missing value for %s\n", flag.c_str());
                std::exit(1);
            }
            return argv[++i];
        };

        if (arg == "--qml-prompts") {
            opt.prompts_path = need_val(arg);
        } else if (arg == "--qml-out") {
            opt.out_path = need_val(arg);
        } else if (arg == "--qml-query-tensor") {
            opt.query_tensor = need_val(arg);
        } else if (arg == "--qml-inj-tensor") {
            opt.inj_tensor = need_val(arg);
        } else if (arg == "--qml-query-layer") {
            opt.query_layer = std::stoi(need_val(arg));
        } else if (arg == "--qml-inj-layer") {
            opt.inj_layer = std::stoi(need_val(arg));
        } else if (arg == "--qml-logical-q") {
            opt.logical_q = std::stoi(need_val(arg));
        } else if (arg == "--qml-logical-inj") {
            opt.logical_inj = std::stoi(need_val(arg));
        } else if (arg == "--qml-loop-pass") {
            opt.loop_pass = std::stoi(need_val(arg));
        } else if (arg == "--qml-branches") {
            opt.num_branches = (uint32_t) std::stoul(need_val(arg));
        } else if (arg == "--qml-max-records") {
            opt.max_records = std::stoi(need_val(arg));
        } else if (arg == "--qml-list-tensors") {
            opt.list_tensors = true;
        } else {
            llama_argv.push_back(argv[i]);
        }
    }

    if (!opt.list_tensors && (opt.prompts_path.empty() || opt.out_path.empty())) {
        print_usage(argc, argv);
        return 1;
    }

    common_params params;
    common_init();
    if (!common_params_parse((int) llama_argv.size(), llama_argv.data(), params, LLAMA_EXAMPLE_COMMON, print_usage)) {
        return 1;
    }

    capture_state st;
    st.query_tensor = opt.query_tensor;
    st.inj_tensor   = opt.inj_tensor;
    st.num_branches = opt.num_branches;
    st.list_tensors = opt.list_tensors;

    params.cb_eval           = cb_eval;
    params.cb_eval_user_data = &st;
    params.warmup            = false;

    llama_backend_init();
    llama_numa_init(params.numa);

    auto llama_init = common_init_from_params(params);
    auto * model    = llama_init->model();
    auto * ctx      = llama_init->context();
    if (!model || !ctx) {
        fprintf(stderr, "qml-capture: failed to initialize model/context\n");
        llama_backend_free();
        return 1;
    }

    const uint32_t d_model = (uint32_t) llama_model_n_embd(model);
    st.d_model = d_model;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const bool add_bos = llama_vocab_get_add_bos(vocab);
    const size_t max_prompt_tokens = (size_t) std::max<int32_t>(64, std::min<int32_t>(params.n_batch, params.n_ctx) - 4);

    if (opt.list_tensors) {
        printf("qml-capture: model d_model=%u, n_layer=%d\n", d_model, llama_model_n_layer(model));
        std::vector<llama_token> probe = common_tokenize(ctx, "Question: What is 2+2?\nAnswer:", add_bos, true);
        st.reset_for_prompt((int64_t) probe.size());
        llama_memory_clear(llama_get_memory(ctx), true);
        common_batch batch = common_batch_get_one(ctx, probe);
        llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        llama_backend_free();
        return 0;
    }

    std::vector<prompt_entry> entries;
    if (!load_prompts_jsonl(opt.prompts_path, opt.max_records, entries)) {
        llama_backend_free();
        return 1;
    }

    std::ofstream out_fh(opt.out_path, std::ios::binary | std::ios::trunc);
    if (!out_fh.is_open()) {
        fprintf(stderr, "qml-capture: unable to open output file: %s\n", opt.out_path.c_str());
        llama_backend_free();
        return 1;
    }

    qmla_header hdr{};
    std::memcpy(hdr.magic, "QMLA", 4);
    hdr.version                = 1;
    hdr.num_records            = 0;
    hdr.d_model                = d_model;
    hdr.num_branches           = opt.num_branches;
    hdr.query_layer            = opt.query_layer;
    hdr.injection_layer        = opt.inj_layer;
    hdr.logical_query_slot     = opt.logical_q;
    hdr.logical_injection_slot = opt.logical_inj;
    hdr.loop_pass              = opt.loop_pass;
    out_fh.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));

    const auto t_start = std::chrono::steady_clock::now();
    uint32_t written = 0;
    uint32_t skipped = 0;

    printf("qml-capture: starting %zu prompts (d_model=%u, branches=%u, q=%s, inj=%s)\n",
        entries.size(), d_model, opt.num_branches, opt.query_tensor.c_str(), opt.inj_tensor.c_str());

    for (size_t i = 0; i < entries.size(); ++i) {
        const auto & e = entries[i];
        std::vector<llama_token> tokens = common_tokenize(ctx, e.prompt, add_bos, true);
        if (tokens.empty()) {
            ++skipped;
            continue;
        }
        if (tokens.size() > max_prompt_tokens) {
            // Keep the tail so the Question + Answer: suffix is preserved
            tokens.erase(tokens.begin(), tokens.begin() + (tokens.size() - max_prompt_tokens));
        }

        st.reset_for_prompt((int64_t) tokens.size());
        llama_memory_clear(llama_get_memory(ctx), true);
        common_batch batch = common_batch_get_one(ctx, tokens);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            fprintf(stderr, "qml-capture: llama_process failed at entry %zu (sample %u)\n", i, e.sample_index);
            ++skipped;
            continue;
        }

        if (!st.got_q || !st.got_inj) {
            fprintf(stderr, "qml-capture: missing tensor at entry %zu (got_q=%d, got_inj=%d)\n",
                i, (int) st.got_q, (int) st.got_inj);
            ++skipped;
            continue;
        }

        qmla_record_header rhdr{e.sample_index, e.role_flag};
        out_fh.write(reinterpret_cast<const char *>(&rhdr), sizeof(rhdr));
        out_fh.write(reinterpret_cast<const char *>(st.h_Lq.data()), st.h_Lq.size() * sizeof(ggml_fp16_t));
        out_fh.write(reinterpret_cast<const char *>(st.h_Linj.data()), st.h_Linj.size() * sizeof(ggml_fp16_t));
        ++written;

        if ((i + 1) % 200 == 0 || (i + 1) == entries.size()) {
            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            printf("qml-capture: %zu/%zu done (written=%u, skipped=%u, %.1fs, %.1f prompts/s)\n",
                i + 1, entries.size(), written, skipped, elapsed, (double) (i + 1) / std::max(elapsed, 1e-6));
            fflush(stdout);
        }
    }

    // Patch final record count in header
    hdr.num_records = written;
    out_fh.seekp(0, std::ios::beg);
    out_fh.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    out_fh.close();

    printf("qml-capture: finished -> %s (%u records written, %u skipped)\n",
        opt.out_path.c_str(), written, skipped);

    llama_backend_free();
    return written > 0 ? 0 : 1;
}
