// Kimi K2.7 Code CUDA GPU backend
// Placeholder — implements kimi_gpu.h for NVIDIA CUDA

#include <cuda_runtime.h>
#include <cuda.h>
#include "kimi_gpu.h"
#include "kimi.h"

struct kimi_gpu_context {
    int device_id;
    int debug;
    cudaStream_t stream;
};

struct kimi_gpu_tensor {
    void *device_ptr;
    size_t size;
    const char *name;
};

struct kimi_gpu_cmdbuf {
    struct kimi_gpu_context *ctx;
    cudaStream_t stream;
};

struct kimi_gpu_context *kimi_gpu_init(int device_id, int debug) {
    struct kimi_gpu_context *ctx = calloc(1, sizeof(struct kimi_gpu_context));
    if (!ctx) return NULL;

    ctx->device_id = device_id;
    ctx->debug = debug;

    cudaSetDevice(device_id);
    cudaStreamCreate(&ctx->stream);

    if (debug) {
        fprintf(stderr, "kimi-cuda: device %d initialized\n", device_id);
    }

    return ctx;
}

void kimi_gpu_free(struct kimi_gpu_context *ctx) {
    if (!ctx) return;
    cudaStreamDestroy(ctx->stream);
    free(ctx);
}

struct kimi_gpu_tensor *kimi_gpu_register_buffer(
    struct kimi_gpu_context *ctx,
    kimi_gpu_buffer_desc *desc) {
    struct kimi_gpu_tensor *t = calloc(1, sizeof(struct kimi_gpu_tensor));
    if (!t) return NULL;

    cudaMalloc(&t->device_ptr, desc->size);
    cudaMemcpyAsync(t->device_ptr, desc->host_ptr, desc->size,
                    cudaMemcpyHostToDevice, ctx->stream);
    t->size = desc->size;
    t->name = desc->name;

    return t;
}

void kimi_gpu_unregister_buffer(struct kimi_gpu_tensor *t) {
    if (!t) return;
    cudaFree(t->device_ptr);
    free(t);
}

struct kimi_gpu_cmdbuf *kimi_gpu_cmdbuf_new(struct kimi_gpu_context *ctx) {
    struct kimi_gpu_cmdbuf *cb = calloc(1, sizeof(struct kimi_gpu_cmdbuf));
    if (!cb) return NULL;
    cb->ctx = ctx;
    cb->stream = ctx->stream;
    return cb;
}

void kimi_gpu_cmdbuf_free(struct kimi_gpu_cmdbuf *cb) {
    free(cb);
}

void kimi_gpu_cmdbuf_reset(struct kimi_gpu_cmdbuf *cb) {
    // no-op for CUDA
}

void kimi_gpu_add_node(struct kimi_gpu_cmdbuf *cb, kimi_gpu_node *node) {
    (void)cb;
    (void)node;
    // TODO: launch CUDA kernel based on node->op
}

int kimi_gpu_exec(struct kimi_gpu_cmdbuf *cb) {
    cudaStreamSynchronize(cb->stream);
    return 0;
}

void kimi_gpu_set_power(struct kimi_gpu_context *ctx, int percent) {
    (void)ctx;
    (void)percent;
}
