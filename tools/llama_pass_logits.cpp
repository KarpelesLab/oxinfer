// llama.cpp's side of `examples/decode_kl.rs --against`: the next-token logits at the last token of
// every 8 of a text, the token ids fed in passes of STEP (1: one at a time, as decoding does).
//
//   llama_pass_logits MODEL IDS_FILE STEP OUT_BIN [THREADS] [f16]
//
// IDS_FILE: whitespace-separated token ids (`decode_kl ... --ids-out FILE`). Writes one f32 row of
// the vocabulary per 8 tokens. The KV cache is f32 unless `f16` is given (llama.cpp's default).
// Build against a llama.cpp checkout (CPU build):
//   g++ -O2 -std=c++17 tools/llama_pass_logits.cpp -I$L/include -I$L/ggml/include \
//       -L$L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin -o llama_pass_logits
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s MODEL IDS_FILE STEP OUT_BIN [THREADS] [f16]\n", argv[0]);
        return 1;
    }
    const int every = 8;
    std::vector<llama_token> ids;
    {
        std::ifstream f(argv[2]);
        long v;
        while (f >> v) ids.push_back((llama_token) v);
    }
    const int step = atoi(argv[3]);
    const int threads = argc > 5 ? atoi(argv[5]) : 32;
    const bool f16 = argc > 6 && std::string(argv[6]) == "f16";
    if (step < 1 || ids.size() < (size_t) every) {
        fprintf(stderr, "STEP must be at least 1 and the text at least %d tokens\n", every);
        return 1;
    }
    ids.resize(ids.size() / every * every);

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    auto cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) ids.size() + 16;
    cp.n_batch = cp.n_ctx;
    cp.n_ubatch = 512;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    if (!f16) {
        cp.type_k = GGML_TYPE_F32;
        cp.type_v = GGML_TYPE_F32;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 1; }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));

    FILE * out = fopen(argv[4], "wb");
    llama_batch b = llama_batch_init(step, 0, 1);
    for (size_t p0 = 0; p0 < ids.size(); p0 += step) {
        const int n = (int) std::min(ids.size() - p0, (size_t) step);
        b.n_tokens = n;
        for (int i = 0; i < n; i++) {
            const size_t p = p0 + i;
            b.token[i] = ids[p];
            b.pos[i] = (llama_pos) p;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = (p + 1) % every == 0;
        }
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed at %zu\n", p0); return 1; }
        for (int i = 0; i < n; i++) {
            if (b.logits[i]) {
                fwrite(llama_get_logits_ith(ctx, i), sizeof(float), nv, out);
            }
        }
    }
    fclose(out);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
