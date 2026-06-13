#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <math.h>
#include <time.h>
#include <stdint.h>
#include <assert.h>

#include "kimi.h"

/* ================================================================
 * GGUF magic & constants
 * ================================================================ */
#define GGUF_MAGIC      0x46554747  /* "GGUF" */
#define GGUF_VERSION    3

#define GGUF_KEY_MAX    4096
#define GGUF_VAL_MAX    (1024*1024)

/* GGUF value types */
enum gguf_value_type {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
};

/* ================================================================
 * GGUF header structures
 * ================================================================ */
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint64_t n_tensors;
    uint64_t n_kv;
} __attribute__((packed)) gguf_header;

typedef struct {
    uint64_t n_dims;
    uint32_t type;
    uint64_t offset;  /* not in header; we compute from tensor data area */
    uint64_t size;    /* computed */
} __attribute__((packed)) gguf_tensor_info;

/* ================================================================
 * Internal GGUF reader
 * ================================================================ */
static uint8_t *gguf_data;      /* mmap base */
static size_t   gguf_size;      /* file size */
static size_t   gguf_pos;       /* read cursor */

static void gguf_seek(size_t pos) {
    gguf_pos = pos;
}

static void gguf_skip(size_t n) {
    gguf_pos += n;
}

static uint8_t gguf_read_u8(void) {
    uint8_t v = *(uint8_t*)(gguf_data + gguf_pos);
    gguf_pos += 1;
    return v;
}

static uint16_t gguf_read_u16(void) {
    uint16_t v = *(uint16_t*)(gguf_data + gguf_pos);
    gguf_pos += 2;
    return v;
}

static uint32_t gguf_read_u32(void) {
    uint32_t v = *(uint32_t*)(gguf_data + gguf_pos);
    gguf_pos += 4;
    return v;
}

static uint64_t gguf_read_u64(void) {
    uint64_t v = *(uint64_t*)(gguf_data + gguf_pos);
    gguf_pos += 8;
    return v;
}

static float gguf_read_f32(void) {
    float v = *(float*)(gguf_data + gguf_pos);
    gguf_pos += 4;
    return v;
}

static double gguf_read_f64(void) {
    double v = *(double*)(gguf_data + gguf_pos);
    gguf_pos += 8;
    return v;
}

static bool gguf_read_bool(void) {
    return gguf_read_u8() != 0;
}

static void gguf_read_string(char *out, size_t max_len) {
    uint64_t len = gguf_read_u64();
    if (len >= max_len) len = max_len - 1;
    memcpy(out, gguf_data + gguf_pos, len);
    out[len] = '\0';
    gguf_pos += len;
}

/* Read a GGUF value at current position, return type */
static int gguf_read_value(char *key_out, size_t key_max,
                           char *val_out, size_t val_max) {
    uint32_t key_len = gguf_read_u32();
    if (key_len >= key_max) key_len = key_max - 1;
    memcpy(key_out, gguf_data + gguf_pos, key_len);
    key_out[key_len] = '\0';
    gguf_pos += key_len;

    int val_type = gguf_read_u32();
    switch (val_type) {
        case GGUF_TYPE_UINT8: {
            uint8_t v = gguf_read_u8();
            snprintf(val_out, val_max, "%u", (unsigned)v);
            return val_type;
        }
        case GGUF_TYPE_INT8: {
            int8_t v = gguf_read_u8();
            snprintf(val_out, val_max, "%d", (int)v);
            return val_type;
        }
        case GGUF_TYPE_UINT16: {
            uint16_t v = gguf_read_u16();
            snprintf(val_out, val_max, "%u", (unsigned)v);
            return val_type;
        }
        case GGUF_TYPE_INT16: {
            int16_t v = gguf_read_u16();
            snprintf(val_out, val_max, "%d", (int)v);
            return val_type;
        }
        case GGUF_TYPE_UINT32: {
            uint32_t v = gguf_read_u32();
            snprintf(val_out, val_max, "%u", (unsigned)v);
            return val_type;
        }
        case GGUF_TYPE_INT32: {
            int32_t v = gguf_read_u32();
            snprintf(val_out, val_max, "%d", (int)v);
            return val_type;
        }
        case GGUF_TYPE_FLOAT32: {
            float v = gguf_read_f32();
            snprintf(val_out, val_max, "%g", v);
            return val_type;
        }
        case GGUF_TYPE_BOOL: {
            bool v = gguf_read_bool();
            snprintf(val_out, val_max, "%s", v ? "true" : "false");
            return val_type;
        }
        case GGUF_TYPE_STRING: {
            gguf_read_string(val_out, val_max);
            return val_type;
        }
        case GGUF_TYPE_ARRAY: {
            uint32_t arr_type = gguf_read_u32();
            uint64_t arr_len  = gguf_read_u64();
            snprintf(val_out, val_max, "array(%u,%lu)", arr_type, (unsigned long)arr_len);
            /* skip array elements */
            for (uint64_t i = 0; i < arr_len; i++) {
                /* we skip by reading according to arr_type */
                switch (arr_type) {
                    case GGUF_TYPE_UINT32:
                    case GGUF_TYPE_INT32:
                        gguf_read_u32(); break;
                    case GGUF_TYPE_FLOAT32:
                        gguf_read_f32(); break;
                    case GGUF_TYPE_STRING: {
                        uint64_t slen = gguf_read_u64();
                        gguf_skip(slen);
                        break;
                    }
                    default:
                        gguf_skip(4); break;
                }
            }
            return val_type;
        }
        case GGUF_TYPE_UINT64: {
            uint64_t v = gguf_read_u64();
            snprintf(val_out, val_max, "%llu", (unsigned long long)v);
            return val_type;
        }
        case GGUF_TYPE_INT64: {
            int64_t v = gguf_read_u64();
            snprintf(val_out, val_max, "%lld", (long long)v);
            return val_type;
        }
        case GGUF_TYPE_FLOAT64: {
            double v = gguf_read_f64();
            snprintf(val_out, val_max, "%g", v);
            return val_type;
        }
        default:
            return -1;
    }
}

/* ================================================================
 * Model metadata keys used by K2.7
 * ================================================================ */
#define KEY_ARCHITECTURE      "tokenizer.ggml.model"
#define KEY_VOCAB_SIZE        "tokenizer.ggml.vocab_size"
#define KEY_CONTEXT_LENGTH    "kimi.context_length"
#define KEY_EMBEDDING_LENGTH  "kimi.embedding_length"
#define KEY_BLOCK_COUNT       "kimi.block_count"
#define KEY_HEAD_COUNT        "kimi.attention.head_count"
#define KEY_HEAD_KV_COUNT     "kimi.attention.head_kv_count"
#define KEY_FF_LENGTH         "kimi.feed_forward_length"
#define KEY_EXPERT_COUNT      "kimi.expert_count"
#define KEY_EXPERT_ACTIVE     "kimi.expert_used_count"
#define KEY_EXPERT_SHARED     "kimi.expert_shared_count"
#define KEY_DENSE_LAYERS      "kimi.dense_layers"

/* ================================================================
 * Tokenizer: HuggingFace BPE (embedded in GGUF)
 * ================================================================ */
struct kimi_tokenizer {
    int   vocab_size;
    int   eos_token;
    int   bos_token;
    int   pad_token;
    int   unknown_token;
    char **vocab;          /* token strings */
    int  *token_lengths;   /* byte length of each token */
    int   max_token_len;   /* longest token in bytes */

    /* BPE merge data */
    int   *merge_ranks;    /* rank for each pair (vocab_size * vocab_size) */
    int   merge_count;
    int   merge_capacity;
};

/* Tokenizer init from GGUF score/vocab arrays */
static int tokenizer_init(kimi_engine *e) {
    /* Find vocab_size in config */
    int n_vocab = e->config.vocab_size;
    if (n_vocab <= 0) return -1;

    /* Allocate tokenizer */
    e->tokenizer = calloc(1, sizeof(struct kimi_tokenizer));
    if (!e->tokenizer) return -1;

    e->tokenizer->vocab_size = n_vocab;
    e->tokenizer->eos_token = 0;
    e->tokenizer->bos_token = 0;
    e->tokenizer->unknown_token = 0;

    /* Allocate vocab */
    e->tokenizer->vocab = calloc(n_vocab, sizeof(char*));
    e->tokenizer->token_lengths = calloc(n_vocab, sizeof(int));
    if (!e->tokenizer->vocab || !e->tokenizer->token_lengths) return -1;

    /* Scan GGUF for score tensors and token strings.
     * In GGUF format, tokenizer data is stored as metadata KV pairs:
     *   tokenizer.ggml.vocab_scores  -> array of floats
     *   tokenizer.ggml.vocab_tokens  -> array of strings
     *
     * We parse these during gguf_parse_metadata phase.
     * For now, we build a placeholder tokenizer that reads from
     * the GGUF tokenizer data section after the metadata.
     */
    /* Find tokenizer data in the GGUF: after metadata, before tensors.
     * Actually tokenizer data is part of metadata KV pairs.
     * We'll handle this in engine_init.
     */
    return 0;
}

/* Simple BPE tokenization (placeholder — real impl reads BPE merges from GGUF) */
int kimi_tokenize(kimi_engine *e, const char *text, kimi_tokens *out) {
    if (!e->tokenizer) return -1;
    /* Simplified: split text into tokens using the vocab.
     * For now, just return a single token for testing.
     */
    (void)text;
    (void)out;
    return 0;
}

int kimi_detokenize(kimi_engine *e, kimi_tokens *tokens, char *out, size_t out_size) {
    if (!e->tokenizer || !tokens || !out) return -1;
    size_t pos = 0;
    for (int i = 0; i < tokens->n_tokens && pos < out_size - 1; i++) {
        int id = tokens->ids[i];
        if (id >= 0 && id < e->tokenizer->vocab_size && e->tokenizer->vocab[id]) {
            size_t len = strlen(e->tokenizer->vocab[id]);
            if (pos + len >= out_size - 1) len = out_size - 1 - pos;
            memcpy(out + pos, e->tokenizer->vocab[id], len);
            pos += len;
        }
    }
    out[pos] = '\0';
    return (int)pos;
}

/* ================================================================
 * Tensor lookup
 * ================================================================ */
static kimi_tensor *kimi_find_tensor(kimi_engine *e, const char *name) {
    for (int i = 0; i < e->n_tensors; i++) {
        if (strcmp(e->tensors[i].name, name) == 0)
            return &e->tensors[i];
    }
    return NULL;
}

/* ================================================================
 * Engine init — GGUF loader
 * ================================================================ */
kimi_engine *kimi_engine_init(const char *model_path,
                              const char *tokenizer_path,
                              kimi_gpu_options *gpu_opts) {
    (void)tokenizer_path;
    (void)gpu_opts;

    /* Open and mmap the GGUF file */
    int fd = open(model_path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "error: cannot open %s\n", model_path);
        return NULL;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        fprintf(stderr, "error: cannot stat %s\n", model_path);
        close(fd);
        return NULL;
    }

    size_t file_size = st.st_size;
    void *mapping = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapping == MAP_FAILED) {
        fprintf(stderr, "error: mmap failed for %s\n", model_path);
        close(fd);
        return NULL;
    }

    /* Initialize GGUF reader */
    gguf_data = (uint8_t*)mapping;
    gguf_size = file_size;
    gguf_pos = 0;

    /* Read GGUF header */
    gguf_header header;
    memcpy(&header, gguf_data, sizeof(header));
    gguf_pos += sizeof(header);

    if (header.magic != GGUF_MAGIC) {
        fprintf(stderr, "error: not a GGUF file (magic=0x%08x)\n", header.magic);
        munmap(mapping, file_size);
        close(fd);
        return NULL;
    }

    if (header.version != GGUF_VERSION) {
        fprintf(stderr, "warning: GGUF version %u, expected %u\n",
                header.version, GGUF_VERSION);
    }

    /* Allocate engine */
    kimi_engine *e = calloc(1, sizeof(kimi_engine));
    if (!e) {
        munmap(mapping, file_size);
        close(fd);
        return NULL;
    }

    e->mapping = mapping;
    e->file_size = file_size;
    e->fd = fd;

    /* Parse metadata KV pairs */
    char key[GGUF_KEY_MAX], val[GGUF_VAL_MAX];
    for (uint64_t i = 0; i < header.n_kv; i++) {
        int vt = gguf_read_value(key, sizeof(key), val, sizeof(val));
        (void)vt;

        /* Parse model config from metadata */
        if (strcmp(key, KEY_ARCHITECTURE) == 0) {
            /* e.g. "kimi_k25" — we accept any kimi_* */
        }
        else if (strcmp(key, KEY_VOCAB_SIZE) == 0) {
            e->config.vocab_size = atoi(val);
        }
        else if (strcmp(key, KEY_CONTEXT_LENGTH) == 0) {
            e->config.ctx_size = atoi(val);
        }
        else if (strcmp(key, KEY_EMBEDDING_LENGTH) == 0) {
            e->config.d_model = atoi(val);
        }
        else if (strcmp(key, KEY_BLOCK_COUNT) == 0) {
            e->config.n_layers = atoi(val);
        }
        else if (strcmp(key, KEY_HEAD_COUNT) == 0) {
            e->config.n_heads = atoi(val);
        }
        else if (strcmp(key, KEY_HEAD_KV_COUNT) == 0) {
            e->config.n_kv_heads = atoi(val);
        }
        else if (strcmp(key, KEY_FF_LENGTH) == 0) {
            e->config.d_ff = atoi(val);
        }
        else if (strcmp(key, KEY_EXPERT_COUNT) == 0) {
            e->config.n_experts = atoi(val);
        }
        else if (strcmp(key, KEY_EXPERT_ACTIVE) == 0) {
            e->config.n_experts_active = atoi(val);
        }
        else if (strcmp(key, KEY_EXPERT_SHARED) == 0) {
            e->config.n_shared_experts = atoi(val);
        }
        else if (strcmp(key, KEY_DENSE_LAYERS) == 0) {
            e->config.n_dense_layers = atoi(val);
        }
    }

    /* Compute derived dimensions */
    if (e->config.n_heads > 0 && e->config.d_model > 0) {
        e->config.d_head = e->config.d_model / e->config.n_heads;
    }
    /* Defaults for K2.7 if metadata missing */
    if (e->config.n_experts_active == 0) e->config.n_experts_active = 8;
    if (e->config.n_shared_experts == 0) e->config.n_shared_experts = 1;
    if (e->config.n_kv_heads == 0) e->config.n_kv_heads = e->config.n_heads;
    if (e->config.ctx_size == 0) e->config.ctx_size = 262144;
    if (e->config.d_model == 0) e->config.d_model = 7168;
    if (e->config.n_heads == 0) e->config.n_heads = 64;
    if (e->config.d_head == 0 && e->config.d_model > 0 && e->config.n_heads > 0)
        e->config.d_head = e->config.d_model / e->config.n_heads;
    if (e->config.d_ff == 0) e->config.d_ff = 2048;
    if (e->config.n_experts == 0) e->config.n_experts = 384;
    if (e->config.n_layers == 0) e->config.n_layers = 61;
    if (e->config.vocab_size == 0) e->config.vocab_size = 160000;

    /* Parse tensor directory */
    e->n_tensors = (int)header.n_tensors;
    e->tensors = calloc(e->n_tensors, sizeof(kimi_tensor));
    if (!e->tensors) {
        kimi_engine_free(e);
        return NULL;
    }

    /* Compute data offset: after header + metadata + tensor directory */
    size_t tensor_data_offset = gguf_pos;

    /* Read tensor info */
    for (int i = 0; i < e->n_tensors; i++) {
        kimi_tensor *t = &e->tensors[i];

        /* Read tensor name */
        uint64_t name_len = gguf_read_u64();
        if (name_len > sizeof(t->name) - 1)
            name_len = sizeof(t->name) - 1;
        memcpy(t->name, gguf_data + gguf_pos, name_len);
        t->name[name_len] = '\0';
        gguf_pos += name_len;

        /* Read dimensions */
        t->n_dims = gguf_read_u64(); /* number of dimensions */
        t->ne = calloc(t->n_dims, sizeof(size_t));
        for (int j = 0; j < t->n_dims; j++) {
            t->ne[j] = gguf_read_u64();
        }

        /* Read type */
        t->type = gguf_read_u32();

        /* Read padding (to align to 32 bytes) */
        /* Tensor offsets are aligned in the file */
    }

    /* Now compute offsets: tensors are stored sequentially after the directory */
    /* Each tensor starts at the next aligned offset */
    size_t data_start = gguf_pos;
    size_t aligned_data_start = (data_start + 31) & ~31;
    gguf_pos = aligned_data_start;

    /* Store tensor offsets */
    for (int i = 0; i < e->n_tensors; i++) {
        kimi_tensor *t = &e->tensors[i];

        /* Compute tensor size */
        size_t tensor_size = 1;
        for (int j = 0; j < t->n_dims; j++) {
            tensor_size *= t->ne[j];
        }
        /* Multiply by type size */
        int type_size = 1;
        switch (t->type) {
            case KIMI_GGML_TYPE_F32:  type_size = 4; break;
            case KIMI_GGML_TYPE_F16:  type_size = 2; break;
            case KIMI_GGML_TYPE_Q8_0: type_size = 10; break; /* block_size=32 */
            case KIMI_GGML_TYPE_Q4_K: type_size = 8; break;  /* block_size=32 */
            case KIMI_GGML_TYPE_Q2_K: type_size = 4; break;  /* block_size=32 */
            case KIMI_GGML_TYPE_IQ2_XXS: type_size = 4; break;
            default: type_size = 4; break;
        }
        t->size = tensor_size * type_size;
        t->offset = gguf_pos;

        /* Align to 32 bytes */
        gguf_pos = (gguf_pos + t->size + 31) & ~31;
    }

    /* Initialize tokenizer */
    if (tokenizer_init(e) != 0) {
        fprintf(stderr, "warning: tokenizer init failed\n");
    }

    fprintf(stderr, "kimi: loaded model: %d layers, %d experts, %d active, "
            "d_model=%d, n_heads=%d, vocab=%d, ctx=%d\n",
            e->config.n_layers, e->config.n_experts,
            e->config.n_experts_active, e->config.d_model,
            e->config.n_heads, e->config.vocab_size,
            e->config.ctx_size);
    fprintf(stderr, "kimi: mmap'd %zu bytes\n", file_size);

    return e;
}

void kimi_engine_free(kimi_engine *e) {
    if (!e) return;

    /* Free tokenizer */
    if (e->tokenizer) {
        if (e->tokenizer->vocab) {
            for (int i = 0; i < e->tokenizer->vocab_size; i++)
                free(e->tokenizer->vocab[i]);
            free(e->tokenizer->vocab);
        }
        free(e->tokenizer->token_lengths);
        free(e->tokenizer->merge_ranks);
        free(e->tokenizer);
    }

    /* Free tensors */
    if (e->tensors) {
        for (int i = 0; i < e->n_tensors; i++)
            free(e->tensors[i].ne);
        free(e->tensors);
    }

    /* Unmap and close */
    if (e->mapping)
        munmap(e->mapping, e->file_size);
    if (e->fd >= 0)
        close(e->fd);

    free(e);
}

/* ================================================================
 * Session
 * ================================================================ */
struct kimi_session_s {
    kimi_engine *engine;
    int ctx_size;

    /* KV cache: flat buffer */
    float *kv_cache;
    size_t kv_cache_size;
    int n_cached_tokens;

    /* Logits buffer */
    float *logits;

    /* Sampling state */
    uint64_t seed;
};

kimi_session *kimi_session_new(kimi_engine *e, int ctx_size) {
    kimi_session *s = calloc(1, sizeof(kimi_session));
    if (!s) return NULL;

    s->engine = e;
    s->ctx_size = ctx_size;
    s->n_cached_tokens = 0;
    s->seed = (uint64_t)time(NULL) ^ (uint64_t)(uintptr_t)s;

    /* Allocate KV cache: n_layers * 2 (K,V) * d_head * n_kv_heads * ctx_size */
    int kv_dim = e->config.d_head * e->config.n_kv_heads;
    s->kv_cache_size = (size_t)e->config.n_layers * 2 * kv_dim * ctx_size;
    s->kv_cache = calloc(s->kv_cache_size, sizeof(float));
    if (!s->kv_cache) {
        free(s);
        return NULL;
    }

    /* Logits: vocab_size */
    s->logits = calloc(e->config.vocab_size, sizeof(float));
    if (!s->logits) {
        free(s->kv_cache);
        free(s);
        return NULL;
    }

    return s;
}

void kimi_session_free(kimi_session *s) {
    if (!s) return;
    free(s->kv_cache);
    free(s->logits);
    free(s);
}

/* ================================================================
 * Sampling
 * ================================================================ */
static uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static float random_float(uint64_t *state) {
    return (float)(xorshift64(state) >> 11) * (1.0f / 0x1.0p53);
}

int kimi_sample(kimi_engine *e, float *logits, int vocab_size,
                float temperature, float top_p, float min_p, int seed) {
    (void)e;
    static uint64_t rng_state = 0;
    if (seed) rng_state = (uint64_t)seed;

    if (temperature <= 0) {
        /* Greedy: argmax */
        int max_i = 0;
        float max_v = logits[0];
        for (int i = 1; i < vocab_size; i++) {
            if (logits[i] > max_v) {
                max_v = logits[i];
                max_i = i;
            }
        }
        return max_i;
    }

    /* Apply temperature */
    float inv_temp = 1.0f / temperature;
    float max_logit = logits[0];
    for (int i = 1; i < vocab_size; i++) {
        if (logits[i] > max_logit) max_logit = logits[i];
    }

    /* Softmax with top-p/min-p filtering */
    float sum = 0;
    float *probs = malloc(vocab_size * sizeof(float));
    int *indices = malloc(vocab_size * sizeof(int));
    int n_candidates = 0;

    /* Min-p: keep tokens with prob >= min_p * max_prob */
    float max_prob = 0;
    for (int i = 0; i < vocab_size; i++) {
        float p = expf((logits[i] - max_logit) * inv_temp);
        probs[i] = p;
        if (p > max_prob) max_prob = p;
        sum += p;
    }

    /* Normalize */
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < vocab_size; i++) {
        probs[i] *= inv_sum;
    }

    /* Min-p filter */
    float min_prob = min_p * max_prob * inv_sum;
    for (int i = 0; i < vocab_size; i++) {
        if (probs[i] >= min_prob) {
            indices[n_candidates++] = i;
        }
    }

    /* Top-p filter (nucleus) on remaining candidates */
    /* Sort by probability descending */
    for (int i = 0; i < n_candidates - 1; i++) {
        for (int j = i + 1; j < n_candidates; j++) {
            if (probs[indices[j]] > probs[indices[i]]) {
                int tmp = indices[i];
                indices[i] = indices[j];
                indices[j] = tmp;
            }
        }
    }

    float cum_prob = 0;
    int cutoff = n_candidates;
    for (int i = 0; i < n_candidates; i++) {
        cum_prob += probs[indices[i]];
        if (cum_prob > top_p) {
            cutoff = i + 1;
            break;
        }
    }

    /* Sample from filtered distribution */
    float r = random_float(&rng_state);
    cum_prob = 0;
    int result = indices[0];
    for (int i = 0; i < cutoff; i++) {
        cum_prob += probs[indices[i]];
        if (r < cum_prob) {
            result = indices[i];
            break;
        }
    }

    free(probs);
    free(indices);
    return result;
}

/* ================================================================
 * Inference loop (prefill + decode)
 * ================================================================ */
int kimi_session_sync(kimi_session *s,
                      kimi_tokens *prompt,
                      int n_predict,
                      float temperature,
                      float top_p,
                      float min_p,
                      int seed,
                      kimi_tokens *result,
                      kimi_session_progress_fn progress,
                      kimi_session_cancel_fn cancel,
                      void *user_data) {
    if (!s || !prompt || !result) return -1;

    kimi_engine *e = s->engine;
    int vocab_size = e->config.vocab_size;

    /* Ensure result buffer */
    if (!result->ids) {
        result->capacity = n_predict;
        result->ids = malloc(result->capacity * sizeof(int));
    }

    /* --- Prefill phase --- */
    /* For each token in prompt, run the model to build KV cache */
    int n_prompt = prompt->n_tokens;
    int n_prefill = n_prompt - s->n_cached_tokens;
    if (n_prefill > 0) {
        /* TODO: actual model graph execution */
        /* For now, we just simulate — placeholder */
        s->n_cached_tokens = n_prompt;
    }

    /* --- Decode phase --- */
    result->n_tokens = 0;
    for (int i = 0; i < n_predict; i++) {
        /* Check cancellation */
        if (cancel && cancel(user_data)) {
            break;
        }

        /* TODO: run model forward for one token (autoregressive) */
        /* For now, placeholder: generate random-like tokens */

        /* Sample next token */
        int next_token = kimi_sample(e, s->logits, vocab_size,
                                     temperature, top_p, min_p, seed);

        /* Check EOS */
        if (next_token == e->tokenizer->eos_token) {
            break;
        }

        /* Store result */
        if (result->n_tokens >= result->capacity) {
            result->capacity *= 2;
            result->ids = realloc(result->ids, result->capacity * sizeof(int));
        }
        result->ids[result->n_tokens++] = next_token;

        /* Progress callback */
        if (progress) {
            char token_buf[16];
            int len = snprintf(token_buf, sizeof(token_buf), "%d", next_token);
            progress(token_buf, user_data);
        }

        /* Update KV cache position */
        s->n_cached_tokens++;
    }

    return result->n_tokens;
}

/* ================================================================
 * KV checkpoint save/load
 * ================================================================ */
int kimi_session_save(kimi_session *s, uint8_t **out, size_t *out_len) {
    if (!s || !out || !out_len) return -1;

    /* Format: magic "KVC" + version + n_cached_tokens + kv_cache */
    size_t header_size = 4 + 4 + 4;
    size_t total = header_size + s->kv_cache_size * sizeof(float);
    *out = malloc(total);
    if (!*out) return -1;

    uint8_t *p = *out;
    memcpy(p, "KVC", 4); p += 4;
    *(uint32_t*)p = 1; p += 4;           /* version */
    *(uint32_t*)p = s->n_cached_tokens; p += 4;
    memcpy(p, s->kv_cache, s->kv_cache_size * sizeof(float));

    *out_len = total;
    return 0;
}

int kimi_session_load(kimi_session *s, uint8_t *in, size_t in_len) {
    if (!s || !in) return -1;

    if (in_len < 12) return -1;
    if (memcmp(in, "KVC", 4) != 0) return -1;

    uint8_t *p = in + 4;
    uint32_t version = *(uint32_t*)p; p += 4;
    (void)version;
    uint32_t n_cached = *(uint32_t*)p; p += 4;

    size_t kv_size = s->kv_cache_size * sizeof(float);
    size_t avail = in_len - 12;
    if (avail < kv_size) kv_size = avail;

    memcpy(s->kv_cache, p, kv_size);
    s->n_cached_tokens = n_cached;
    return 0;
}
