# PLAN: Kimi-K2.7-Code Server

This plan describes how to build a self-contained native inference server for Kimi K2.7-Code, modeled on the architectural patterns of ds4 (DwarfStar). The K2.7-Code model is a 1.3T Mixture-of-Experts LLM with 49B active parameters, using Multi-head Latent Attention (MLA), Compressed Sparse Attention (CSA), and a 1M-token context window.

---

## 1. Architecture Overview

A single C program (`kimi-server`) that owns the entire stack:

```
CLI / HTTP Client
        │
        ▼
kimi_session API
        │
        ├── kimi_session_sync() — prefill + decode loop
        ├── kimi_session_save() — checkpoint KV to buffer
        └── kimi_session_load() — restore KV from buffer
                │
                ▼
        kimi.c (inference engine)
                │
                ├── GGUF loader (mmap)
                ├── Model graph builder (K2.7 MLA + MoE)
                ├── Tokenizer (HuggingFace BPEGGUF)
                └── Backend dispatch → GPU (Metal/CUDA/ROCm) or CPU
                        │
                        ▼
                kimi_gpu.h / kimi_metal.m / kimi_cuda.cu / rocm/*.cuh
```

**Key design choices (inherited from ds4):**
1. Single-worker thread model — server owns one `kimi_session` (live KV cache + logits) and queues client jobs to it, keeping graph mutations in one place.
2. mmap-based GGUF loading — tensor data stays in kernel page cache; GPU backends wrap mmap slices as zero-copy buffers.
3. KV cache managed as a byte-prefix key-value store on disk — checkpoints named by SHA-256 of the rendered text prefix.
4. Distributed inference via coordinator/worker TCP protocol — workers own contiguous model slices.
5. Quantization is model-specific — K2.7 uses 2-bit (IQ2XXS) routed experts for RAM-constrained machines, 4-bit (Q4K) for high-RAM.

---

## 2. GGUF Loading (kimi.c)

### Approach
Follow ds4's mmap-based loading pattern exactly:

```c
// From ds4.c — replicate for kimi:
int fd = open(path, O_RDONLY);
size_t file_size = lseek(fd, 0, SEEK_END);
void *mapping = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
```

Parse GGUF header sequentially:
1. Read magic (`GGUF`), version, tensor count, metadata KV pairs.
2. Read tensor directory: name, dimensions, ggml_type, offset, size.
3. Build tensor index: `kimi_tensor` struct with name, shape, type, offset, size.
4. Validate model shape against known K2.7 layout (reject mismatches).
5. For GPU backends: wrap mmap slices as device buffers (Metal `MTLBuffer` with no-copy, CUDA with `cuMemAlloc` + `cuMemcpyHtoD`).
6. For SSD streaming: allocate CPU buffers, load experts on demand.

### Key structures

```c
typedef struct {
    char name[256];
    int n_dims;
    size_t *ne;        // shape dimensions
    enum ggml_type type;
    size_t offset;     // byte offset in mmap
    size_t size;       // byte size
} kimi_tensor;

typedef struct {
    // mmap state
    void *mapping;
    size_t file_size;
    int fd;
    // tensor index
    kimi_tensor *tensors;
    int n_tensors;
    // model config
    int n_layers;
    int n_experts;
    int n_experts_active;   // top-K per token
    int d_model;
    int d_head;
    int n_heads;
    int d_ff;
    int vocab_size;
    int ctx_size;
    // tokenizer
    struct kimi_tokenizer *tokenizer;
    // backend handle
    void *gpu_ctx;
    // SSD state
    struct kimi_ssd_cache_plan *ssd_plan;
} kimi_engine;
```

---

## 3. Model Architecture (Kimi K2.7-Code)

Based on ds4's MODEL_CARD.md patterns and the K2.7 architecture:

### Compressed Sparse Attention (CSA)

Each layer keeps a raw sliding-window KV cache for the latest **128 tokens** (high-res local context). After the raw window, layers use compressed KV rows at ratios:

| Layers | Compression Ratio | Extra State |
|--------|-------------------|-------------|
| 0, 1 (first two) | none (raw 128-token window) | — |
| Even layers 2+ | 4:1 | compressed KV + indexer KV |
| Odd layers 3+ | 128:1 | compressed KV |

Compression is time-axis pooling: several token positions → one KV row.

### Multi-head Latent Attention (MLA)

Implement as:
- `kimi_attn_q` — query projection
- `kimi_attn_kv` — key/value projection (with latent compression)
- `kimi_attn_o` — output projection

### Mixture of Experts (MoE)

K2.7-Code: 1.3T total, 49B active — 1 shared expert + 192 routed experts (top-8 active per token).

```c
typedef struct {
    kimi_tensor *shared_expert;      // used by every token
    kimi_tensor *routed_experts;     // [n_experts] — loaded on demand
    kimi_tensor *gate;               // router weights
} kimi_moe;
```

### Other components
- `kimi_embed` — token embeddings
- `kimi_norm` — RMS normalization
- `kimi_swiglu` — SwiGLU feed-forward (shared expert FFN)
- `kimi_head` — output unembedding
- RoPE with YaRN scaling (1M token context)

---

## 4. Inference Loop (kimi_session_sync)

### Prefill phase
1. Tokenize prompt via `kimi_tokenize()`.
2. Detect KV cache reuse: if new prompt starts with existing cache prefix, extend from there; otherwise cold-start.
3. For each prefill chunk (up to `ctx_size` tokens):
   - Run entire model graph once for all tokens in chunk.
   - Compress KV: raw tokens → sliding window + compressed rows (ratio-4 and ratio-128).
   - Store compressed KV for later decode.
4. Finalize: compute logits for the last token position.

### Decode phase (autoregressive)
1. For each generated token:
   - Run model graph for the single new token.
   - Sample next token from logits (temperature, top-p, min-p, seed).
   - Update KV cache: push raw token into sliding window, update compressed rows.
2. Continue until `n_predict` reached, stop token, or cancellation.
3. Return generated tokens + optional tool calls.

### KV reuse optimization
- If the new prompt's byte prefix matches a cached checkpoint, load that checkpoint and only prefill the suffix.
- If the token prefix matches exactly, skip re-tokenization and load cached graph state directly.

---

## 5. Session API (kimi.h)

Mirror ds4.h's public interface:

```c
typedef struct kimi_engine_s kimi_engine;
typedef struct kimi_session_s kimi_session;

// Engine lifecycle
kimi_engine *kimi_engine_init(const char *model_path, const char *tokenizer_path,
                              struct kimi_gpu_options *gpu_opts);
void kimi_engine_free(kimi_engine *e);

// Session lifecycle
kimi_session *kimi_session_new(kimi_engine *e, int ctx_size);
void kimi_session_free(kimi_session *s);

// Inference
int kimi_session_sync(kimi_session *s, kimi_tokens *prompt,
                      int n_predict, float temperature, float top_p,
                      float min_p, int seed, int n_ctx,
                      kimi_tokens *result,
                      kimi_session_progress_fn progress,
                      kimi_session_cancel_fn cancel,
                      void *user_data);

// KV checkpoint
int kimi_session_save(kimi_session *s, uint8_t **out, size_t *out_len);
int kimi_session_load(kimi_session *s, uint8_t *in, size_t in_len);
```

### Thread safety contract
- `kimi_engine` is read-only after init — safe to share across threads.
- `kimi_session` is single-threaded — all mutations happen on one worker thread.
- Server architecture: client threads parse HTTP and queue jobs; one worker thread owns the session and runs all inference.

---

## 6. HTTP Server (kimi_server.c)

### Architecture
- Blocking thread-per-connection model (not async).
- Each client connection parsed by a small thread, then job queued to the single worker thread.
- Worker thread owns `kimi_session` and all live KV cache.

### API endpoints (OpenAI-compatible)

| Method | Path | Description |
|--------|------|-------------|
| POST | /v1/chat/completions | Chat completions with streaming |
| POST | /v1/completions | Text completions |
| GET  | /v1/models | List available models |
| GET  | /health | Health check |

### Request handling
- Parse JSON body with minimal recursive descent parser (no external lib).
- Extract: messages array, system prompt, temperature, top_p, max_tokens, stream flag, tools definitions.
- Convert chat messages → K2.7 internal prompt format (chat template built into server).
- Handle streaming: chunked transfer encoding, SSE-style token delivery.

### Streaming
- Token-by-token SSE delivery: `data: {"token":"...","finished":false}\n\n`.
- Final message: `data: [DONE]\n\n`.
- Thread synchronization: worker pushes tokens to a ring buffer; HTTP thread reads and sends.

### Chat template
Built-in template for Kimi models (hardcoded, not configurable at runtime):
```
{system}\n\nUser: {user}\n\nAssistant:
```

DSML (DeepSeek Markup Language) for tool calls: `<tool>tool_name\n{"args":...}</tool>`.

---

## 7. KV Cache Management

### In-RAM KV Cache (kimi_session)
- Flat buffer of KV rows for all layers, layer-interleaved.
- Per token: raw sliding window (128 tokens × 2 key/value tensors) + compressed rows (ratio-4 and ratio-128) + indexer KV for even layers.
- Total RAM: `ctx_size × n_layers × kv_dim × 2`.

### On-Disk KV Cache (kimi_kvstore.c)
- File format: binary with magic `KVC`, version header, then serialized session state.
- Naming: SHA-256 hex of the rendered text byte prefix.
- Key-value semantics: directory of `.kvcache` files.
- Lookup: hash the incoming prompt prefix → find matching checkpoint → load if hit.
- Eviction: LRU with access-time tracking (6-hour half-life decay).
- Compression: optional Q8_0 or Q6K quantization of stored KV.
- Extension flags: tool map, responses visible, thinking visible, session title.
- Budget: configurable max bytes per directory.

---

## 8. SSD Streaming (kimi_ssd.h / kimi_ssd.c)

For machines with less RAM than the full model requires (e.g., 64GB for a 153GB Q4 model).

### Mechanism
- Shared experts stay in RAM permanently.
- Routed experts loaded on demand from SSD.
- Cache planning: given a RAM budget, compute how many routed experts can be cached.
- For prefill: each layer's weights loaded from SSD just before that layer executes, overlapping I/O with computation.

### Key functions
```c
kimi_ssd_cache_plan kimi_ssd_auto_cache_plan(kimi_engine *e, size_t ram_budget);
int kimi_ssd_cache_experts_for_byte_budget(kimi_engine *e, size_t byte_budget);
void kimi_ssd_memory_lock_acquire(kimi_engine *e, size_t bytes);
void kimi_ssd_memory_lock_release(kimi_engine *e);
```

### CLI arguments
- `--streaming-cache 16gb` — 16 GiB RAM budget for expert cache.
- `--streaming-cache 8` — cache 8 routed experts.

---

## 9. Distributed Inference (kimi_distributed.h / kimi_distributed.c)

### Architecture
- Coordinator/worker model over TCP.
- Roles: `KIMI_DISTRIBUTED_COORDINATOR`, `KIMI_DISTRIBUTED_WORKER`, `KIMI_DISTRIBUTED_NONE`.
- Workers own contiguous model layer slices (e.g., layers 0–20 on machine A, 21–42 on machine B).
- Coordinator splits prompts, dispatches work, gathers results.

### Protocol
Binary TCP with magic `KIMID`, message types:

| Type | Description |
|------|-------------|
| HELLO | Handshake with capabilities |
| ERROR | Error response |
| WORK | Token IDs + flags (input HC, output logits, reset) |
| RESULT | Output logits (or partial for sliced layers) |
| SNAPSHOT_SAVE_REQ | Coordinator requests KV snapshot save |
| SNAPSHOT_BEGIN | Worker begins snapshot |
| SNAPSHOT_CHUNK | Chunk of snapshot data |
| SNAPSHOT_DONE | Snapshot complete |
| SNAPSHOT_LOAD_BEGIN | Coordinator sends snapshot for load |

### KV Snapshot Distribution
- Save: coordinator sends SNAPSHOT_SAVE_REQ → workers respond with BEGIN + CHUNK + DONE.
- Load: coordinator sends SNAPSHOT_LOAD_BEGIN → workers reconstruct their slice.
- Saved KV payload format is identical to local checkpoints — workers load only their owned layer slices.

### Configuration
```c
typedef struct {
    enum { KIMI_DISTRIBUTED_NONE, KIMI_DISTRIBUTED_COORDINATOR, KIMI_DISTRIBUTED_WORKER } role;
    char listen_host[256];
    int listen_port;
    char coordinator_host[256];
    int coordinator_port;
    int prefill_chunk_size;
    int prefill_window;
    int activation_bits;
    bool replay_check;
} kimi_distributed_options;
```

---

## 10. Quantization Formats

### K2.7-Code quantizations
- `IQ2XXS` (2-bit): routed experts only, ~81 GB on disk. For 96GB/128GB machines.
- `Q4K` (4-bit): routed experts, ~153 GB on disk. For 256GB+.
- Mixed `Q2+Q4`: mostly Q2 routed experts, last 6 layers at Q4, ~98 GB. For 128GB MacBooks.

### Per-tensor types
| Component | Type |
|-----------|------|
| Compressors (KV projections) | F16 |
| Indexer KV | F16 |
| Attention projections (Q, K, V, O) | Q8_0 |
| Shared expert | Q8 |
| Output (head/unembed) | Q8 |
| Routed expert down-projection | Q2K or Q4K |
| Attention projection (post-compression) | AProjQ8 |

---

## 11. Build System (Makefile)

### Targets
| Target | Backend | Platform |
|--------|---------|----------|
| `make` | Metal | macOS |
| `make cpu` | CPU reference | macOS |
| `make cuda` | CUDA | Linux (NVIDIA) |
| `make cuda-spark` | CUDA (DGX Spark) | Linux |
| `make strix-halo` | ROCm | Linux (AMD) |
| `make rocm` | ROCm | Linux |

### Core objects
- Metal: `kimi.o` + `kimi_distributed.o` + `kimi_ssd.o` + `kimi_metal.o` (ObjC)
- CUDA: `kimi.o` + `kimi_distributed.o` + `kimi_ssd.o` + `kimi_cuda.o` (CUDA C++)
- CPU: `kimi_cpu.o` + `kimi_distributed.o` + `kimi_ssd.o`

### Flags
- `CC ?= cc`, `CFLAGS ?= -O3 -ffast-math -g -mcpu=native -Wall -Wextra -std=c99`
- macOS Metal: `-framework Foundation -framework Metal`
- Linux CUDA: `nvcc -O3 -g -lineinfo --use_fast_math`
- Linux ROCm: `-O3 -ffast-math -g -D__HIP_PLATFORM_AMD__ --offload-arch=gfx1151`

---

## 12. File Map

| File | Purpose |
|------|---------|
| `kimi.h` | Main header — public engine/session API, type definitions |
| `kimi.c` | Inference engine — GGUF loading, model graph, prefill/decode loop, backend dispatch |
| `kimi_server.c` | HTTP server — OpenAI-compatible API, streaming, chat templates |
| `kimi_cli.c` | CLI interface — one-shot and interactive modes |
| `kimi_gpu.h` | GPU abstraction layer — opaque tensor API, command buffer lifecycle |
| `kimi_ssd.h` / `kimi_ssd.c` | SSD streaming — cache planning, expert loading, memory locking |
| `kimi_kvstore.h` / `kimi_kvstore.c` | Disk KV cache — file format, lookup, eviction, serialization |
| `kimi_distributed.h` / `kimi_distributed.c` | Distributed inference — coordinator/worker TCP protocol |
| `kimi_agent.c` | Agent implementation — terminal UI, tool calling, session management |
| `kimi_metal.m` | Metal GPU kernels (Objective-C) |
| `kimi_cuda.cu` | CUDA kernels (CUDA C++) |
| `Makefile` | Build system |
| `download_model.sh` | GGUF model downloader |

---

## 13. Implementation Order

### Phase 1 — Core Engine (Week 1)
1. `kimi.h` — public API, type definitions, enums.
2. `kimi.c` — GGUF loader (mmap), tokenizer, model graph builder.
3. CPU backend (reference) — verify prefill + decode loop correctness.
4. Basic CLI (`kimi_cli.c`) — load model, run prompt, print tokens.

### Phase 2 — GPU Backend (Week 2)
5. `kimi_gpu.h` — opaque tensor API, command buffer lifecycle.
6. `kimi_metal.m` — Metal graph builder (primary target: MacBooks).
7. `kimi_cuda.cu` — CUDA kernel implementation (Linux NVIDIA).
8. Wire GPU backend into inference loop.

### Phase 3 — Server & KV Cache (Week 3)
9. `kimi_kvstore.c` — disk KV cache with SHA-256 naming, LRU eviction.
10. `kimi_server.c` — HTTP server, OpenAI API, streaming, chat templates.
11. Wire KV cache reuse into server session management.

### Phase 4 — Advanced Features (Week 4)
12. `kimi_ssd.c` — SSD streaming for low-RAM machines.
13. `kimi_distributed.c` — TCP coordinator/worker protocol.
14. `kimi_agent.c` — terminal UI agent with tool calling.
15. `Makefile` — all build targets.
16. `download_model.sh` — model downloader script.
