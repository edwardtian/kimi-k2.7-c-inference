// Kimi K2.7 Code Metal GPU backend
// Placeholder — implements kimi_gpu.h for Apple Metal

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "kimi_gpu.h"
#include "kimi.h"

struct kimi_gpu_context {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    int device_id;
    int debug;
};

struct kimi_gpu_tensor {
    id<MTLBuffer> buffer;
    size_t size;
    const char *name;
};

struct kimi_gpu_cmdbuf {
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> encoder;
    struct kimi_gpu_context *ctx;
};

struct kimi_gpu_context *kimi_gpu_init(int device_id, int debug) {
    struct kimi_gpu_context *ctx = calloc(1, sizeof(struct kimi_gpu_context));
    if (!ctx) return NULL;

    @autoreleasepool {
        ctx->device = MTLCreateSystemDefaultDevice();
        ctx->queue = [ctx->device newCommandQueue];
        ctx->device_id = device_id;
        ctx->debug = debug;

        if (debug) {
            NSLog(@"kimi-metal: device %@", ctx->device.name);
        }
    }

    return ctx;
}

void kimi_gpu_free(struct kimi_gpu_context *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        ctx->queue = nil;
        ctx->device = nil;
    }
    free(ctx);
}

struct kimi_gpu_tensor *kimi_gpu_register_buffer(
    struct kimi_gpu_context *ctx,
    kimi_gpu_buffer_desc *desc) {
    struct kimi_gpu_tensor *t = calloc(1, sizeof(struct kimi_gpu_tensor));
    if (!t) return NULL;

    @autoreleasepool {
        t->buffer = [ctx->device newBufferWithBytes:desc->host_ptr
                                              length:desc->size
                                             options:MTLResourceStorageModeShared];
        t->size = desc->size;
        t->name = desc->name;
    }

    return t;
}

void kimi_gpu_unregister_buffer(struct kimi_gpu_tensor *t) {
    if (!t) return;
    @autoreleasepool {
        t->buffer = nil;
    }
    free(t);
}

struct kimi_gpu_cmdbuf *kimi_gpu_cmdbuf_new(struct kimi_gpu_context *ctx) {
    struct kimi_gpu_cmdbuf *cb = calloc(1, sizeof(struct kimi_gpu_cmdbuf));
    if (!cb) return NULL;

    @autoreleasepool {
        cb->cb = [ctx->queue commandBuffer];
        cb->encoder = [cb->cb computeCommandEncoder];
        cb->ctx = ctx;
    }

    return cb;
}

void kimi_gpu_cmdbuf_free(struct kimi_gpu_cmdbuf *cb) {
    if (!cb) return;
    @autoreleasepool {
        [cb->encoder endEncoding];
        [cb->cb commit];
        cb->encoder = nil;
        cb->cb = nil;
    }
    free(cb);
}

void kimi_gpu_cmdbuf_reset(struct kimi_gpu_cmdbuf *cb) {
    @autoreleasepool {
        [cb->encoder endEncoding];
        [cb->cb commit];
        cb->encoder = [cb->cb computeCommandEncoder];
    }
}

void kimi_gpu_add_node(struct kimi_gpu_cmdbuf *cb, kimi_gpu_node *node) {
    (void)cb;
    (void)node;
    // TODO: dispatch Metal compute kernel based on node->op
}

int kimi_gpu_exec(struct kimi_gpu_cmdbuf *cb) {
    @autoreleasepool {
        [cb->encoder endEncoding];
        [cb->cb commit];
        [cb->cb waitUntilCompleted];
    }
    return 0;
}

void kimi_gpu_set_power(struct kimi_gpu_context *ctx, int percent) {
    (void)ctx;
    (void)percent;
}
