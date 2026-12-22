// scribe-tokenize: tokenize many texts with llama.cpp in one process, for
// tools/tokenizer/gen_golden.py. llama-tokenize loads the vocabulary again for
// every text, which is too slow for half a million of them.
//
// Usage: scribe-tokenize MODEL.gguf < requests > replies
//
// Integers are little-endian u32. A request is one flags byte (1: add_special,
// 2: parse_special), the length in bytes and the text, so a text can hold any
// byte. The reply starts with `key=value` lines about the vocabulary and an
// empty line. Then each request gets the number of ids and the ids.

#include "common.h"
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

bool read_u32(uint32_t & value) {
    unsigned char b[4];
    if (std::fread(b, 1, 4, stdin) != 4) {
        return false;
    }
    value = b[0] | b[1] << 8 | b[2] << 16 | (uint32_t) b[3] << 24;
    return true;
}

void write_u32(uint32_t value) {
    const unsigned char b[4] = {
        (unsigned char) value, (unsigned char) (value >> 8), (unsigned char) (value >> 16), (unsigned char) (value >> 24)};
    std::fwrite(b, 1, 4, stdout);
}

std::string metadata(const llama_model * model, const char * key) {
    char buf[256];
    const int32_t n = llama_model_meta_val_str(model, key, buf, sizeof buf);
    return n < 0 ? "" : std::string(buf);
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s MODEL.gguf < requests > replies\n", argv[0]);
        return 2;
    }
    // Keep warnings and errors, without the metadata listing.
    llama_log_set(
        [](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
                std::fputs(text, stderr);
            }
        },
        nullptr);
    llama_backend_init();
    llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], params);
    if (!model) {
        std::fprintf(stderr, "scribe-tokenize: cannot load %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::printf("model=%s\n", metadata(model, "tokenizer.ggml.model").c_str());
    std::printf("pre=%s\n", metadata(model, "tokenizer.ggml.pre").c_str());
    std::printf("n_tokens=%d\n", llama_vocab_n_tokens(vocab));
    std::printf("bos_id=%d\n", llama_vocab_bos(vocab));
    std::printf("eos_id=%d\n", llama_vocab_eos(vocab));
    std::printf("add_bos=%d\n", llama_vocab_get_add_bos(vocab));
    std::printf("add_eos=%d\n\n", llama_vocab_get_add_eos(vocab));

    int flags;
    while ((flags = std::fgetc(stdin)) != EOF) {
        uint32_t size = 0;
        std::string text;
        bool ok = flags <= 3 && read_u32(size);
        if (ok) {
            text.resize(size);
            ok = std::fread(&text[0], 1, size, stdin) == size;
        }
        if (!ok) {
            std::fprintf(stderr, "scribe-tokenize: malformed request\n");
            return 1;
        }
        const std::vector<llama_token> ids = common_tokenize(vocab, text, flags & 1, flags & 2);
        write_u32((uint32_t) ids.size());
        for (const llama_token id : ids) {
            write_u32((uint32_t) id);
        }
    }
    llama_model_free(model);
    if (std::fflush(stdout) != 0 || std::ferror(stdout)) {
        std::fprintf(stderr, "scribe-tokenize: cannot write the reply\n");
        return 1;
    }
    return 0;
}
