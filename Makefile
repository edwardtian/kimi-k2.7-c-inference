# Kimi-K2.7-Code Server Makefile
# Modeled after ds4 (DwarfStar) build system

CC      ?= cc
CFLAGS  ?= -O3 -ffast-math -g -Wall -Wextra -std=c99 -pthread
LDFLAGS ?= -lm -pthread

# Default: CPU-only build (reference)
ifndef BACKEND
    BACKEND = cpu
endif

# macOS Metal
ifeq ($(BACKEND),metal)
    CFLAGS  += -D__KIMI_METAL__ -framework Foundation -framework Metal -framework MetalKit
    LDFLAGS += -framework Foundation -framework Metal -framework MetalKit
    OBJS = kimi.o kimi_server.o kimi_cli.o kimi_metal.o
endif

# Linux CUDA
ifeq ($(BACKEND),cuda)
    CFLAGS  += -D__KIMI_CUDA__
    LDFLAGS += -lcuda -lcudart
    OBJS = kimi.o kimi_server.o kimi_cli.o kimi_cuda.o
endif

# Linux ROCm
ifeq ($(BACKEND),rocm)
    CFLAGS  += -D__KIMI_ROCM__ -D__HIP_PLATFORM_AMD__
    LDFLAGS += -lamdhip64
    OBJS = kimi.o kimi_server.o kimi_cli.o kimi_rocm.o
endif

# CPU-only fallback
ifeq ($(BACKEND),cpu)
    OBJS = kimi.o kimi_server.o kimi_cli.o
endif

# Default target
all: kimi-server kimi

# Object files
kimi.o: kimi.c kimi.h
	$(CC) $(CFLAGS) -c kimi.c -o kimi.o

kimi_server.o: kimi_server.c kimi.h
	$(CC) $(CFLAGS) -c kimi_server.c -o kimi_server.o

kimi_cli.o: kimi_cli.c kimi.h
	$(CC) $(CFLAGS) -c kimi_cli.c -o kimi_cli.o

kimi_metal.o: kimi_metal.m kimi.h kimi_gpu.h
	$(CC) $(CFLAGS) -c kimi_metal.m -o kimi_metal.o

kimi_cuda.o: kimi_cuda.cu kimi.h kimi_gpu.h
	nvcc -O3 -g -lineinfo --use_fast_math -c kimi_cuda.cu -o kimi_cuda.o

kimi_rocm.o: kimi_rocm.cu kimi.h kimi_gpu.h
	hipcc -O3 -ffast-math -g -D__HIP_PLATFORM_AMD__ --offload-arch=gfx1151 \
	       -c kimi_rocm.cu -o kimi_rocm.o

# Link
kimi-server: kimi.o kimi_server.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

kimi: kimi.o kimi_cli.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

# Clean
clean:
	rm -f *.o kimi-server kimi

# Download model
download:
	./download_model.sh

.PHONY: all clean download
