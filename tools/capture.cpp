// llama.cpp b12977, qwen4exp. One fresh prefill per prompt, no generation.
#include "llama.h"
#include "ggml-backend.h"
#include <nlohmann/json.hpp>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs = std::filesystem;
using json = nlohmann::json;
using namespace std;

static void check(bool ok, const string &what) {
    if (!ok) throw runtime_error(what);
}

struct Capture {
    int width = 0, tokens = 0;
    int64_t channels = 0;
    vector<vector<float>> layers;
    string error;
    int seen = 0;
};

static int index_of(const char *s) {
    int i = -1;
    const char *end = s + strlen(s);
    auto r = from_chars(s, end, i);
    return r.ec == errc{} && r.ptr == end && i >= 0 ? i : -1;
}

static bool cb_eval(ggml_tensor *t, bool ask, void *opaque) noexcept {
    auto &c = *static_cast<Capture *>(opaque);
    try {
        if (!c.tokens || !c.error.empty()) return false;
        // src/models/qwen4exp.cpp:559-562 names the complete post-FFN
        // residual "l_last". Alias only that node's debug label after
        // scheduling. No graph operations, weights or values are changed.
        if (ask && strncmp(t->name, "l_last-", 7) == 0) {
            int i = index_of(t->name + 7);
            if (i >= 0 && i < int(c.layers.size())) ggml_format_name(t, "l_out-%d", i);
        }
        if (strncmp(t->name, "l_out-", 6) != 0) return false;
        int i = index_of(t->name + 6);
        if (i < 0 || i >= int(c.layers.size())) return false;
        if (ask) return true;
        check(i == c.seen++, "duplicate or out-of-order layer " + to_string(i));
        check(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t), "expected contiguous float32");
        // [embedding, hyperconnection stream, token, 1]. The final layer
        // may already have been cropped by llama.cpp to the last token.
        check(t->ne[0] == c.width && t->ne[1] > 0 && t->ne[3] == 1 &&
              (t->ne[2] == c.tokens || (i+1 == int(c.layers.size()) && t->ne[2] == 1)),
              "unexpected residual shape at layer " + to_string(i));
        if (!c.channels) c.channels = t->ne[1];
        check(c.channels == t->ne[1], "inconsistent stream count");
        auto &v = c.layers[i];
        v.resize(c.width * c.channels);
        ggml_backend_tensor_get(t, v.data(), (t->ne[2]-1)*t->nb[2], v.size()*sizeof(float));
        return true;
    } catch (const exception &e) {
        c.error = e.what();
        return false;
    }
}

static void save_npy(const fs::path &path, const vector<float> &v) {
    // NumPy v1.0, little-endian float32 on Windows x64.
    string h = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + to_string(v.size()) + ",), }";
    h.append((64 - (10 + h.size() + 1) % 64) % 64, ' ');
    h += '\n';
    uint16_t len = static_cast<uint16_t>(h.size());
    ofstream f;
    f.exceptions(ios::failbit | ios::badbit);
    f.open(path, ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    f.write(reinterpret_cast<const char *>(&len), 2);
    f.write(h.data(), len);
    f.write(reinterpret_cast<const char *>(v.data()), v.size()*sizeof(float));
    f.close();
}

int main(int argc, char **argv) try {
    check(argc == 5, "capture RUNTIME_DIR MODEL.gguf prompts.json NEW_OUTPUT_DIR");
    const auto prompts = json::parse(ifstream(argv[3]));
    check(prompts.is_array() && prompts.size() == 20, "expected 20 prompts");
    const fs::path root(argv[4]);
    check(!fs::exists(root), "use a new capture directory");
    ggml_backend_load_all_from_path(argv[1]);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto *model = llama_model_load_from_file(argv[2], mp);
    check(model, "llama_model_load_from_file failed");
    char arch[64] = {};
    check(llama_model_meta_val_str(model, "general.architecture", arch, sizeof arch) > 0 &&
          string(arch) == "qwen4exp", "expected qwen4exp");
    const auto *vocab = llama_model_get_vocab(model);
    Capture c;
    c.width = llama_model_n_embd(model);
    const int n = llama_model_n_layer(model);
    check(n > 3, "insufficient decoder layers");
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = cp.n_ubatch = 128;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &c;
    auto *ctx = llama_init_from_model(model, cp);
    check(ctx, "llama_init_from_model with cb_eval failed");
    auto *batch = llama_batch_ext_init(ctx);
    check(batch, "llama_batch_ext_init failed");
    fs::create_directories(root);
    json manifest = {{"model", fs::path(argv[2]).filename().string()}, {"architecture", arch},
        {"layers", n}, {"embedding", c.width}, {"position", "last prompt token"},
        {"native", "l_last"}, {"alias", "l_out"}, {"prompts", json::array()}};
    int k = 0;
    for (const auto &p : prompts) {
        const string id = p.at("prompt_id"), text = p.at("prompt");
        check(id == "p" + to_string(101+k++).substr(1), "unexpected prompt id");
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch_ext_clear(batch);
        vector<llama_token> tok(cp.n_batch);
        int nt = llama_tokenize(vocab, text.data(), int(text.size()), tok.data(), int(tok.size()), true, false);
        check(nt > 0 && nt <= int(cp.n_ubatch), "tokenization or batch size error");
        tok.resize(nt);
        for (int j=0; j<nt; ++j) {
            llama_pos pos = j;
            check(llama_batch_ext_add_token(batch, 0, tok[j]) == j &&
                  llama_batch_ext_set_pos(batch, j, &pos), "invalid batch position");
        }
        check(llama_batch_ext_set_output_logits(batch, nt-1, true), "cannot set last output");
        c.layers.assign(n, {});
        c.seen = 0;
        c.tokens = nt;
        int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        llama_synchronize(ctx);
        c.tokens = 0;
        check(c.error.empty(), id + ": " + c.error);
        check(rc == 0, id + ": llama_process returned " + to_string(rc));
        check(c.seen == n, id + ": received " + to_string(c.seen) + " of " + to_string(n) + " residuals");
        fs::create_directory(root / id);
        for (int i=0; i<n; ++i) {
            const auto &v = c.layers[i];
            check(!v.empty(), "missing layer");
            bool nonzero = false;
            for (float x : v) { check(isfinite(x), "nonfinite residual"); nonzero |= x != 0; }
            check(nonzero, "zero residual");
            save_npy(root / id / ("l_out-" + to_string(i) + ".npy"), v);
        }
        manifest["prompts"].push_back({{"prompt_id", id}, {"tokens", tok}});
        cout << id << " tokens=" << nt << " layers=" << n << " shape=" << c.width << "x" << c.channels << endl;
    }
    manifest["channels"] = c.channels;
    ofstream out(root / "manifest.json");
    out << manifest.dump(2) << endl;
    check(out.good(), "failed to write manifest");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const exception &e) {
    cerr << "capture: " << e.what() << endl;
    return 1;
}
