#ifndef KIMI_GPU_H
#define KIMI_GPU_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

/* ================================================================
 * GPU abstraction layer
 * Opaque tensor API, command buffer lifecycle.
 * Backend-specific implementations in kimi_metal.m / kimi_cuda.cu.
 * ================================================================ */

/* Opaque GPU context */
struct kimi_gpu_context;

/* Opaque tensor handle */
struct kimi_gpu_tensor;

/* Opaque command buffer */
struct kimi_gpu_cmdbuf;

/* ================================================================
 * GPU buffer descriptor
 * ================================================================ */
typedef struct {
    const char *name;
    void       *host_ptr;   /* mmap base + offset */
    size_t      size;       /* byte size */
    int         device;     /* target device index */
} kimi_gpu_buffer_desc;

/* ================================================================
 * Graph node types
 * ================================================================ */
typedef enum {
    KIMI_GPU_NORM_RMS,
    KIMI_GPU_MATMUL,
    KIMI_GPU_SOFTMAX,
    KIMI_GPU_ROPE,
    KIMI_GPU_SWIGLU,
    KIMI_GPU_ADD,
    KIMI_GPU_MUL,
    KIMI_GPU_SILU,
    KIMI_GPU_MOE_GATE,
    KIMI_GPU_MOE_EXPERT,
    KIMI_GPU_RMS_NORM,
    KIMI_GPU_ATTN_Q,
    KIMI_GPU_ATTN_KV,
    KIMI_GPU_ATTN_OUT,
    KIMI_GPU_ATTN_FLASH,
    KIMI_GPU_KV_COMPRESS,
} kimi_gpu_op;

/* ================================================================
 * Graph node
 * ================================================================ */
typedef struct kimi_gpu_node_s {
    kimi_gpu_op              op;
    struct kimi_gpu_tensor  *src[4];
    struct kimi_gpu_tensor  *dst;
    float                    f32_param[4];
    int                      i32_param[4];
    struct kimi_gpu_node_s  *next;
} kimi_gpu_node;

/* ================================================================
 * Public GPU API
 * ================================================================ */

/* Context lifecycle */
struct kimi_gpu_context *kimi_gpu_init(int device_id, int debug);
void kimi_gpu_free(struct kimi_gpu_context *ctx);

/* Buffer management */
struct kimi_gpu_tensor *kimi_gpu_register_buffer(
    struct kimi_gpu_context *ctx,
    kimi_gpu_buffer_desc *desc);
void kimi_gpu_unregister_buffer(struct kimi_gpu_tensor *t);

/* Command buffer lifecycle */
struct kimi_gpu_cmdbuf *kimi_gpu_cmdbuf_new(struct kimi_gpu_context *ctx);
void kimi_gpu_cmdbuf_free(struct kimi_gpu_cmdbuf *cb);
void kimi_gpu_cmdbuf_reset(struct kimi_gpu_cmdbuf *cb);

/* Graph building */
void kimi_gpu_add_node(struct kimi_gpu_cmdbuf *cb, kimi_gpu_node *node);

/* Execute command buffer (blocking) */
int kimi_gpu_exec(struct kimi_gpu_cmdbuf *cb);

/* Power control */
void kimi_gpu_set_power(struct kimi_gpu_context *ctx, int percent);

#endif /* KIMI_GPU_H */
