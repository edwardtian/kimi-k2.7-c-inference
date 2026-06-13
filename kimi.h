#ifndef KIMI_H
#define KIMI_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __APPLE__
#include <TargetConditionals.h>
#endif

/* ================================================================
 * Version
 * ================================================================ */
#define KIMI_VERSION "0.1.0"

/* ================================================================
 * GGUF types (subset of ggml types used by K2.7)
 * ================================================================ */
enum kimi_ggml_type {
    KIMI_GGML_TYPE_F32        = 0,
    KIMI_GGML_TYPE_F16        = 1,
    KIMI_GGML_TYPE_Q4_0       = 2,
    KIMI_GGML_TYPE_Q4_K       = 20,
    KIMI_GGML_TYPE_Q6_K       = 21,
    KIMI_GGML_TYPE_Q8_0       = 8,
    KIMI_GGML_TYPE_Q8_K       = 22,
    KIMI_GGML_TYPE_IQ2_XXS    = 27,
    KIMI_GGML_TYPE_IQ2_XS     = 28,
    KIMI_GGML_TYPE_IQ2_S      = 29,
    KIMI_GGML_TYPE_IQ3_XXS    = 30,
    KIMI_GGML_TYPE_IQ3_S      = 31,
    KIMI_GGML_TYPE_IQ1_S      = 32,
    KIMI_GGML_TYPE_IQ4_NX     = 33,
    KIMI_GGML_TYPE_IQ3_S_X    = 34,
    KIMI_GGML_TYPE_IQ3_M      = 35,
    KIMI_GGML_TYPE_Q2_K       = 26,
    KIMI_GGML_TYPE_IQ2_S_X    = 36,
};

/* ================================================================
 * Tensor descriptor
 * ================================================================ */
typedef struct {
    char     name[256];
    int      n_dims;
    size_t  *ne;          /* shape dimensions */
    int      type;        /* enum kimi_ggml_type */
    size_t   offset;      /* byte offset in mmap */
    size_t   size;        /* byte size */
} kimi_tensor;

/* ================================================================
 * Model configuration (read from GGUF metadata)
 * ================================================================ */
typedef struct {
    int n_layers;            /* total transformer layers (dense + MoE) */
    int n_dense_layers;      /* dense layers (K2.7: 1) */
    int n_experts;           /* total routed experts */
    int n_experts_active;    /* top-K selected per token */
    int d_model;             /* attention hidden dimension */
    int d_head;              /* per-head dimension */
    int n_heads;             /* number of attention heads */
    int d_ff;                /* expert hidden dimension */
    int vocab_size;          /* vocabulary size */
    int ctx_size;            /* maximum context length */
    int n_shared_experts;    /* shared experts count */
    int d_compressed;        /* compressed KV dimension */
    int d_indexer;           /* indexer dimension */
    int n_kv_heads;          /* KV heads (MLA latent) */
} kimi_model_config;

/* ================================================================
 * GPU options
 * ================================================================ */
typedef struct {
    int device_id;           /* GPU device index */
    int flash_attn;          /* use flash attention */
    int no_attn;             /* skip attention (benchmark) */
    int power;               /* target GPU usage % (0=100 default) */
    int debug;               /* print GPU debug info */
} kimi_gpu_options;

/* ================================================================
 * Engine (read-only, thread-safe)
 * ================================================================ */
typedef struct kimi_engine_s {
    /* mmap state */
    void   *mapping;
    size_t  file_size;
    int     fd;

    /* tensor index */
    kimi_tensor *tensors;
    int n_tensors;

    /* model config */
    kimi_model_config config;

    /* tokenizer (embedded in GGUF) */
    struct kimi_tokenizer *tokenizer;

    /* backend handle */
    void *gpu_ctx;

    /* SSD state */
    struct kimi_ssd_cache_plan *ssd_plan;
} kimi_engine;

/* ================================================================
 * Session (single-threaded, owns live KV cache)
 * ================================================================ */
typedef struct kimi_session_s kimi_session;

/* ================================================================
 * Token array
 * ================================================================ */
typedef struct {
    int    *ids;
    int     n_tokens;
    int     capacity;
} kimi_tokens;

/* ================================================================
 * Progress / cancel callbacks
 * ================================================================ */
typedef int (*kimi_session_progress_fn)(const char *token, void *user_data);
typedef int (*kimi_session_cancel_fn)(void *user_data);

/* ================================================================
 * Public API
 * ================================================================ */

/* Engine lifecycle */
kimi_engine *kimi_engine_init(const char *model_path,
                              const char *tokenizer_path,
                              kimi_gpu_options *gpu_opts);
void kimi_engine_free(kimi_engine *e);

/* Session lifecycle */
kimi_session *kimi_session_new(kimi_engine *e, int ctx_size);
void kimi_session_free(kimi_session *s);

/* Inference: returns tokens generated */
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
                      void *user_data);

/* KV checkpoint save/load */
int kimi_session_save(kimi_session *s, uint8_t **out, size_t *out_len);
int kimi_session_load(kimi_session *s, uint8_t *in, size_t in_len);

/* Tokenizer */
int kimi_tokenize(kimi_engine *e, const char *text, kimi_tokens *out);
int kimi_detokenize(kimi_engine *e, kimi_tokens *tokens, char *out, size_t out_size);

/* Sampling helpers */
int kimi_sample(kimi_engine *e, float *logits, int vocab_size,
                float temperature, float top_p, float min_p, int seed);

#endif /* KIMI_H */
