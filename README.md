# Kimi K2.7 Code Server

A native inference server for [Kimi K2.7 Code](https://huggingface.co/moonshotai/Kimi-K2.7-Code), modeled on the architectural patterns of [DwarfStar (ds4)](https://github.com/antirez/ds4). This is a self-contained C inference engine with an OpenAI-compatible HTTP API.

## Architecture

Single C program, no external dependencies beyond system libs:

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
```

## Model

Kimi K2.7 Code is a 1.3T Mixture-of-Experts LLM with 49B active parameters:

- **Architecture**: 61 layers (1 dense + 60 MoE), MLA attention, SwiGLU
- **Experts**: 384 routed, top-8 per token, 1 shared expert
- **Context**: 256K tokens (compressed sparse attention)
- **Quantization**: IQ2_XXS (2-bit, ~81GB) or Q4_K (4-bit, ~153GB)
- **Vocab**: 160K tokens

## Build

```bash
# CPU-only reference build
make

# macOS Metal
make BACKEND=metal

# Linux CUDA
make BACKEND=cuda

# Linux ROCm (Strix Halo)
make BACKEND=rocm
```

## Usage

```bash
# Download a model
./download_model.sh q2

# Start server
./kimi-server -m kimi-k2.7.gguf -p 8080

# CLI chat
./kimi -m kimi-k2.7.gguf -p "Hello, who are you?" -n 100
```

## API

OpenAI-compatible HTTP API:

| Method | Path | Description |
|--------|------|-------------|
| POST | /v1/chat/completions | Chat completions with streaming |
| GET  | /v1/models | List available models |
| GET  | /health | Health check |

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "kimi-k2.7-code",
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": true
  }'
```

## Files

| File | Purpose |
|------|---------|
| `kimi.h` | Public API, type definitions |
| `kimi.c` | Inference engine — GGUF loading, model graph, inference loop |
| `kimi_server.c` | HTTP server — OpenAI API, streaming, chat templates |
| `kimi_cli.c` | CLI interface — one-shot and interactive modes |
| `kimi_gpu.h` | GPU abstraction layer |
| `kimi_metal.m` | Metal GPU kernels (macOS) |
| `kimi_cuda.cu` | CUDA kernels (Linux NVIDIA) |
| `kimi_rocm.cu` | ROCm kernels (Linux AMD) |
| `kimi_kvstore.c` | Disk KV cache |
| `kimi_ssd.c` | SSD streaming |
| `kimi_distributed.c` | Distributed inference |
| `Makefile` | Build system |
| `download_model.sh` | Model downloader |

## License

Modified MIT License — see LICENSE file.
