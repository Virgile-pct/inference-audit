// Noise measurement, cheater-generated answers: generate answers with one model,
// then score them under the reference model with the exact chat context used to
// generate them.
//
//   gen:   llama-noise-genscore gen   -m model.gguf -p prompts.txt -o out.jsonl [-ngl N] [--temp T] [--seed S] [--max N]
//   score: llama-noise-genscore score -m ref.gguf   -i out.jsonl  -o scores.jsonl [-ngl N] [--temp T]
//   both:  [--top-k K] [--top-p P] [--min-p M]  (truncation before the temperature, llama.cpp order)
//          [-t N]  (CPU threads, llama.cpp's default when absent)
//   tok:   llama-noise-genscore tok   -m ref.gguf   -i texts.jsonl -o out.jsonl
//
// tok turns answers collected as text (from a remote node) into the same
// prompt/response token ids gen writes, so score can rate them: each input line
// carries "prompt_hex" and "text_hex", the UTF-8 user message and answer as hex.
//
// gen writes one line per prompt with the prompt and response token ids (plus a
// readable .txt beside it). score writes, per response token, whether it is the
// reference's top choice, its log-probability at temperature 1 and at --temp,
// the entropy and variance of the reference's tempered distribution, which a
// likelihood test for sampled answers needs, and the tempered probability mass
// strictly above the chosen token, for a calibration (PIT) test. With truncation,
// these come from the reference's own truncated support, and a chosen token
// outside it is flagged in "out". "top5" lists the reference's five best tokens
// at each position as [id, log-probability at temperature 1].
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct options {
    std::string mode, model, prompts, input, output, system;
    int ngl = 99;
    float temp = 0.0f;
    uint32_t seed = 1234;
    int max_tokens = 200;
    // Truncation, applied in llama.cpp's default order before the temperature:
    // top-k, then top-p, then min-p. Off by default.
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    // Append the empty thinking block a Qwen3 template adds when thinking is off
    // (enable_thinking=false), as a serving node with reasoning disabled renders it.
    bool think_off = false;
    // CPU threads for decode and prompt processing; 0 keeps llama.cpp's default.
    int threads = 0;

    bool truncates() const { return top_k > 0 || top_p < 1.0f || min_p > 0.0f; }
};

static bool parse(int argc, char ** argv, options & o) {
    if (argc < 2) {
        return false;
    }
    o.mode = argv[1];
    for (int i = 2; i + 1 < argc; i += 2) {
        const std::string key = argv[i];
        const char * value = argv[i + 1];
        if (key == "-m") { o.model = value; }
        else if (key == "-p") { o.prompts = value; }
        else if (key == "-i") { o.input = value; }
        else if (key == "-o") { o.output = value; }
        else if (key == "--system") { o.system = value; }
        else if (key == "-ngl") { o.ngl = std::atoi(value); }
        else if (key == "--temp") { o.temp = std::strtof(value, nullptr); }
        else if (key == "--seed") { o.seed = (uint32_t) std::strtoul(value, nullptr, 10); }
        else if (key == "--max") { o.max_tokens = std::atoi(value); }
        else if (key == "--top-k") { o.top_k = std::atoi(value); }
        else if (key == "--top-p") { o.top_p = std::strtof(value, nullptr); }
        else if (key == "--min-p") { o.min_p = std::strtof(value, nullptr); }
        else if (key == "--think-off") { o.think_off = std::atoi(value) != 0; }
        else if (key == "-t") { o.threads = std::atoi(value); }
        else { return false; }
    }
    return !o.model.empty() && !o.output.empty() && (o.mode == "gen" || o.mode == "score" || o.mode == "tok");
}

static void fill_batch(llama_batch_ext * batch, const std::vector<llama_token> & tokens, llama_pos pos_0,
                       int first_output, int last_output) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < (int) tokens.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    for (int i = first_output; i <= last_output; ++i) {
        llama_batch_ext_set_output_logits(batch, i, true);
    }
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    const int n = -llama_tokenize(vocab, text.c_str(), text.size(), nullptr, 0, true, true);
    std::vector<llama_token> tokens(n);
    if (llama_tokenize(vocab, text.c_str(), text.size(), tokens.data(), tokens.size(), true, true) < 0) {
        std::fprintf(stderr, "tokenize failed\n");
        std::exit(1);
    }
    return tokens;
}

static std::string chat_prompt(const llama_model * model, const std::string & user, const std::string & system);

static std::string chat_prompt(const options & o, const llama_model * model, const std::string & user) {
    return chat_prompt(model, user, o.system) + (o.think_off ? "<think>\n\n</think>\n\n" : "");
}

static std::string chat_prompt(const llama_model * model, const std::string & user, const std::string & system) {
    const char * tmpl = llama_model_chat_template(model, nullptr);
    // An optional system turn, for templates that add a default one when none is given.
    llama_chat_message messages[2] = {{"system", system.c_str()}, {"user", user.c_str()}};
    llama_chat_message * first = system.empty() ? messages + 1 : messages;
    const size_t count = system.empty() ? 1 : 2;
    std::vector<char> buf(user.size() * 2 + system.size() * 2 + 256);
    int n = llama_chat_apply_template(tmpl, first, count, true, buf.data(), buf.size());
    if (n > (int) buf.size()) {
        buf.resize(n);
        n = llama_chat_apply_template(tmpl, first, count, true, buf.data(), buf.size());
    }
    if (n < 0 && tmpl != nullptr && std::strstr(tmpl, "<|turn>") != nullptr) {
        // Gemma 4's template is not among llama_chat_apply_template's built-ins; its
        // single-user-turn rendering (after the BOS the tokenizer adds) is this.
        return "<|turn>user\n" + user + "<turn|>\n<|turn>model\n";
    }
    if (n < 0) {
        std::fprintf(stderr, "chat template failed\n");
        std::exit(1);
    }
    return std::string(buf.data(), n);
}

static void write_ids(FILE * f, const char * key, const std::vector<llama_token> & ids) {
    std::fprintf(f, "\"%s\":[", key);
    for (size_t i = 0; i < ids.size(); ++i) {
        std::fprintf(f, i ? ",%d" : "%d", ids[i]);
    }
    std::fprintf(f, "]");
}

static std::vector<llama_token> read_ids(const std::string & line, const char * key) {
    std::vector<llama_token> ids;
    const std::string tag = std::string("\"") + key + "\":[";
    size_t at = line.find(tag);
    if (at == std::string::npos) {
        return ids;
    }
    const char * p = line.c_str() + at + tag.size();
    while (*p && *p != ']') {
        char * end = nullptr;
        ids.push_back((llama_token) std::strtol(p, &end, 10));
        p = (*end == ',') ? end + 1 : end;
    }
    return ids;
}

static std::string read_hex(const std::string & line, const char * key) {
    std::string bytes;
    const std::string tag = std::string("\"") + key + "\"";
    size_t at = line.find(tag);
    if (at == std::string::npos) {
        return bytes;
    }
    // Past the key, the colon and any spaces, to the opening quote of the value.
    at = line.find('"', line.find(':', at + tag.size()));
    if (at == std::string::npos) {
        return bytes;
    }
    for (size_t i = at + 1; i + 1 < line.size() && line[i] != '"'; i += 2) {
        bytes.push_back((char) std::strtol(line.substr(i, 2).c_str(), nullptr, 16));
    }
    return bytes;
}

static int run_tok(const options & o, llama_model * model, const llama_vocab * vocab) {
    std::ifstream in(o.input);
    FILE * out = std::fopen(o.output.c_str(), "wb");
    if (!in || !out) {
        std::fprintf(stderr, "cannot open input or output\n");
        return 1;
    }
    std::string line;
    int index = 0;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        const std::vector<llama_token> prompt = tokenize(vocab, chat_prompt(o, model, read_hex(line, "prompt_hex")));
        // The answer continues the prompt: no BOS, but its special tokens (Qwen3's
        // empty <think></think> block) map to their own ids, as when generated.
        const std::string text = read_hex(line, "text_hex");
        const int n = -llama_tokenize(vocab, text.c_str(), text.size(), nullptr, 0, false, true);
        std::vector<llama_token> response(std::max(n, 0));
        if (n > 0 && llama_tokenize(vocab, text.c_str(), text.size(), response.data(), response.size(), false, true) < 0) {
            std::fprintf(stderr, "tokenize failed\n");
            return 1;
        }
        std::fprintf(out, "{\"i\":%d,", index);
        write_ids(out, "prompt_tokens", prompt);
        std::fprintf(out, ",");
        write_ids(out, "response_tokens", response);
        std::fprintf(out, "}\n");
        ++index;
    }
    std::printf("tokenized %d answers\n", index);
    std::fclose(out);
    return 0;
}

static int run_gen(const options & o, llama_model * model, llama_context * ctx, const llama_vocab * vocab) {
    std::ifstream in(o.prompts);
    FILE * out = std::fopen(o.output.c_str(), "wb");
    FILE * text = std::fopen((o.output + ".txt").c_str(), "wb");
    if (!in || !out || !text) {
        std::fprintf(stderr, "cannot open prompts or output\n");
        return 1;
    }
    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (o.temp > 0.0f) {
        if (o.top_k > 0) { llama_sampler_chain_add(smpl, llama_sampler_init_top_k(o.top_k)); }
        if (o.top_p < 1.0f) { llama_sampler_chain_add(smpl, llama_sampler_init_top_p(o.top_p, 1)); }
        if (o.min_p > 0.0f) { llama_sampler_chain_add(smpl, llama_sampler_init_min_p(o.min_p, 1)); }
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(o.temp));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(o.seed));
    } else {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    }
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    std::string user;
    int index = 0, total = 0;
    while (std::getline(in, user)) {
        if (user.empty()) {
            continue;
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        const std::vector<llama_token> prompt = tokenize(vocab, chat_prompt(o, model, user));
        std::vector<llama_token> response;
        std::vector<llama_token> next = prompt;
        llama_pos pos = 0;
        std::string answer;
        std::string decode_lp;
        while ((int) response.size() < o.max_tokens) {
            fill_batch(batch, next, pos, (int) next.size() - 1, (int) next.size() - 1);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                std::fprintf(stderr, "decode failed\n");
                return 1;
            }
            pos += (llama_pos) next.size();
            const llama_token token = llama_sampler_sample(smpl, ctx, -1);
            if (llama_vocab_is_eog(vocab, token)) {
                break;
            }
            response.push_back(token);
            // Log-probability of the drawn token under the raw distribution, read
            // while decoding one token at a time (as a serving runtime does).
            {
                const float * logits = llama_get_logits_ith(ctx, -1);
                const int n_vocab = llama_vocab_n_tokens(vocab);
                float max_logit = logits[0];
                for (int v = 1; v < n_vocab; ++v) { max_logit = std::max(max_logit, logits[v]); }
                double sum = 0.0;
                for (int v = 0; v < n_vocab; ++v) { sum += std::exp((double) logits[v] - max_logit); }
                char num[48];
                std::snprintf(num, sizeof(num), "%s%.9g", decode_lp.empty() ? "" : ",",
                              (double) logits[token] - max_logit - std::log(sum));
                decode_lp += num;
            }
            char piece[256];
            const int n = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, true);
            if (n > 0) {
                answer.append(piece, n);
            }
            next.assign(1, token);
        }
        std::fprintf(out, "{\"i\":%d,", index);
        write_ids(out, "prompt_tokens", prompt);
        std::fprintf(out, ",");
        write_ids(out, "response_tokens", response);
        std::fprintf(out, ",\"decode_lp\":[%s]}\n", decode_lp.c_str());
        std::fprintf(text, "=== %d\n%s\n%s\n\n", index, user.c_str(), answer.c_str());
        total += (int) response.size();
        std::printf("%3d %4zu tokens\n", index, response.size());
        std::fflush(stdout);
        ++index;
    }
    std::printf("generated %d tokens over %d prompts\n", total, index);
    llama_batch_ext_free(batch);
    llama_sampler_free(smpl);
    std::fclose(out);
    std::fclose(text);
    return 0;
}

// The tokens llama.cpp's top-k, top-p and min-p samplers keep, in that order,
// from raw (temperature 1) logits: the support the sampler then draws from.
static void support_of(const float * logits, int n_vocab, const options & o, std::vector<int> & keep) {
    keep.resize(n_vocab);
    for (int v = 0; v < n_vocab; ++v) { keep[v] = v; }
    const auto by_logit = [logits](int a, int b) { return logits[a] > logits[b]; };
    const int k = o.top_k > 0 ? std::min(o.top_k, n_vocab) : n_vocab;
    std::partial_sort(keep.begin(), keep.begin() + k, keep.end(), by_logit);
    keep.resize(k);
    if (o.top_p < 1.0f) {
        double sum = 0.0;
        for (int v : keep) { sum += std::exp((double) logits[v] - logits[keep[0]]); }
        double cum = 0.0;
        size_t last = keep.size();
        for (size_t i = 0; i < keep.size(); ++i) {
            cum += std::exp((double) logits[keep[i]] - logits[keep[0]]) / sum;
            if (cum >= o.top_p) { last = i + 1; break; }
        }
        keep.resize(last);
    }
    if (o.min_p > 0.0f) {
        const float min_logit = logits[keep[0]] + std::log(o.min_p);
        size_t i = 1;
        while (i < keep.size() && logits[keep[i]] >= min_logit) { ++i; }
        keep.resize(i);
    }
}

static int run_score(const options & o, llama_context * ctx, const llama_vocab * vocab) {
    std::ifstream in(o.input);
    FILE * out = std::fopen(o.output.c_str(), "wb");
    if (!in || !out) {
        std::fprintf(stderr, "cannot open input or output\n");
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const double inv_t = o.temp > 0.0f ? 1.0 / o.temp : 1.0;
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    std::string line;
    std::vector<double> scaled(n_vocab);
    std::vector<int> support;
    while (std::getline(in, line)) {
        const std::vector<llama_token> prompt = read_ids(line, "prompt_tokens");
        const std::vector<llama_token> response = read_ids(line, "response_tokens");
        if (prompt.empty() || response.empty()) {
            continue;
        }
        std::vector<llama_token> all = prompt;
        all.insert(all.end(), response.begin(), response.end());
        const int first = (int) prompt.size() - 1;
        const int last = (int) all.size() - 2;
        llama_memory_clear(llama_get_memory(ctx), true);
        fill_batch(batch, all, 0, first, last);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            std::fprintf(stderr, "decode failed\n");
            return 1;
        }
        std::string match = "[", lp1 = "[", lpt = "[", ent = "[", var = "[", rank = "[", above_mass = "[", outside = "[", top5 = "[";
        char num[64];
        for (size_t k = 0; k < response.size(); ++k) {
            const float * logits = llama_get_logits_ith(ctx, first + (int) k);
            const llama_token chosen = response[k];
            int top = 0, above = 0;
            float max_logit = logits[0];
            for (int v = 1; v < n_vocab; ++v) {
                if (logits[v] > max_logit) { max_logit = logits[v]; top = v; }
            }
            double sum1 = 0.0;
            for (int v = 0; v < n_vocab; ++v) {
                sum1 += std::exp((double) logits[v] - max_logit);
                if (logits[v] > logits[chosen]) { ++above; }
            }
            const double log_z1 = std::log(sum1);
            // The reference's five best tokens at temperature 1, so a top-1 minus
            // top-2 margin can be read at any position and compared across backends.
            int best[5];
            int n_best = 0;
            for (int v = 0; v < n_vocab; ++v) {
                if (n_best == 5 && logits[v] <= logits[best[4]]) { continue; }
                int j = n_best < 5 ? n_best++ : 4;
                while (j > 0 && logits[v] > logits[best[j - 1]]) { best[j] = best[j - 1]; --j; }
                best[j] = v;
            }
            top5 += k ? ",[" : "[";
            for (int b = 0; b < n_best; ++b) {
                std::snprintf(num, sizeof(num), "%s[%d,%.6g]", b ? "," : "", best[b],
                              (double) logits[best[b]] - max_logit - log_z1);
                top5 += num;
            }
            top5 += "]";
            // The tempered distribution the sampler draws from: the whole vocabulary,
            // or the reference's own truncated support when the request truncates.
            if (o.truncates()) {
                support_of(logits, n_vocab, o, support);
            } else {
                support.resize(n_vocab);
                for (int v = 0; v < n_vocab; ++v) { support[v] = v; }
            }
            double sumt = 0.0;
            bool inside = false;
            for (int v : support) {
                scaled[v] = ((double) logits[v] - max_logit) * inv_t;
                sumt += std::exp(scaled[v]);
                inside = inside || v == chosen;
            }
            const double log_zt = std::log(sumt);
            double h = 0.0, m2 = 0.0, mass_above = 0.0;
            for (int v : support) {
                const double lp = scaled[v] - log_zt;
                const double p = std::exp(lp);
                h -= p * lp;
                m2 += p * lp * lp;
                if (inside && scaled[v] > scaled[chosen]) { mass_above += p; }
            }
            // A token outside the reference's support has probability 0 under it:
            // reported apart, with neutral likelihood fields.
            const double lp_chosen = inside ? scaled[chosen] - log_zt : 0.0;
            if (!inside) { h = 0.0; m2 = 0.0; mass_above = 0.5; }
            const char * sep = k ? "," : "";
            std::snprintf(num, sizeof(num), "%s%d", sep, inside ? 0 : 1); outside += num;
            std::snprintf(num, sizeof(num), "%s%d", sep, top == chosen ? 1 : 0); match += num;
            std::snprintf(num, sizeof(num), "%s%d", sep, above); rank += num;
            std::snprintf(num, sizeof(num), "%s%.6g", sep, (double) logits[chosen] - max_logit - log_z1); lp1 += num;
            std::snprintf(num, sizeof(num), "%s%.6g", sep, lp_chosen); lpt += num;
            std::snprintf(num, sizeof(num), "%s%.6g", sep, h); ent += num;
            std::snprintf(num, sizeof(num), "%s%.6g", sep, m2 - h * h); var += num;
            std::snprintf(num, sizeof(num), "%s%.6g", sep, mass_above); above_mass += num;
        }
        const size_t i_at = line.find("\"i\":");
        const int index = i_at == std::string::npos ? -1 : std::atoi(line.c_str() + i_at + 4);
        std::fprintf(out, "{\"i\":%d,\"temp\":%g,\"match\":%s],\"rank\":%s],\"lp1\":%s],\"lpt\":%s],\"H\":%s],\"V\":%s],\"above\":%s],\"out\":%s],\"top5\":%s]}\n",
                     index, o.temp, match.c_str(), rank.c_str(), lp1.c_str(), lpt.c_str(), ent.c_str(), var.c_str(),
                     above_mass.c_str(), outside.c_str(), top5.c_str());
    }
    llama_batch_ext_free(batch);
    std::fclose(out);
    return 0;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    options o;
    if (!parse(argc, argv, o)) {
        std::fprintf(stderr, "usage: %s gen|score|tok -m model -o out [-p prompts | -i samples] [-ngl N] [--temp T] [--seed S] [--max N]\n", argv[0]);
        return 1;
    }
    llama_log_set([](enum ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            std::fprintf(stderr, "%s", text);
        }
    }, nullptr);
    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = o.ngl;
    llama_model * model = llama_model_load_from_file(o.model.c_str(), model_params);
    if (!model) {
        std::fprintf(stderr, "cannot load %s\n", o.model.c_str());
        return 1;
    }
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 1024;
    ctx_params.n_batch = 1024;
    if (o.threads > 0) {
        ctx_params.n_threads = o.threads;
        ctx_params.n_threads_batch = o.threads;
    }
    llama_context * ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        std::fprintf(stderr, "cannot create context\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int rc = o.mode == "gen" ? run_gen(o, model, ctx, vocab)
                 : o.mode == "tok" ? run_tok(o, model, vocab)
                                   : run_score(o, ctx, vocab);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return rc;
}
