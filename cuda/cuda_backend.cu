#include "cuda_backend.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

namespace {

__global__ void ReduceAddKernel(const float* __restrict__ a,
                                const float* __restrict__ b,
                                float* __restrict__ out,
                                std::size_t n) {
    std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

struct CudaDualContext {
    bool initialized = false;
    std::size_t maxBytes = 0;
    int numChunks = 8;

    float* hostPinned[2] = {nullptr, nullptr};
    float* dPeer[2] = {nullptr, nullptr};
    cudaStream_t d2hStream[2] = {nullptr, nullptr};
    cudaStream_t h2dStream[2] = {nullptr, nullptr};
    std::vector<cudaEvent_t> d2hDone[2];
};

CudaDualContext g_ctx;

bool CheckCuda(cudaError_t err, const char* file, int line) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[CUDA Backend] error at %s:%d: %s\n",
                     file, line, cudaGetErrorString(err));
        return false;
    }
    return true;
}

#define CHECK_CUDA_RET(call)                 \
    do {                                     \
        if (!CheckCuda((call), __FILE__, __LINE__)) { \
            return false;                    \
        }                                    \
    } while (0)

} // namespace

bool InitCudaBackend(std::size_t maxBytes, int numChunks) {
    if (g_ctx.initialized) {
        DestroyCudaBackend();
    }
    if (maxBytes == 0 || numChunks <= 0) {
        return false;
    }

    int deviceCount = 0;
    CHECK_CUDA_RET(cudaGetDeviceCount(&deviceCount));
    if (deviceCount < 2) {
        std::fprintf(stderr, "[CUDA Backend] need at least 2 GPUs, found %d\n", deviceCount);
        return false;
    }

    g_ctx.maxBytes = maxBytes;
    g_ctx.numChunks = numChunks;

    for (int d = 0; d < 2; ++d) {
        if (!CheckCuda(cudaSetDevice(d), __FILE__, __LINE__) ||
            !CheckCuda(cudaMallocHost(&g_ctx.hostPinned[d], maxBytes), __FILE__, __LINE__) ||
            !CheckCuda(cudaMalloc(&g_ctx.dPeer[d], maxBytes), __FILE__, __LINE__) ||
            !CheckCuda(cudaStreamCreate(&g_ctx.d2hStream[d]), __FILE__, __LINE__) ||
            !CheckCuda(cudaStreamCreate(&g_ctx.h2dStream[d]), __FILE__, __LINE__)) {
            DestroyCudaBackend();
            return false;
        }
        g_ctx.d2hDone[d].resize(static_cast<std::size_t>(numChunks), nullptr);
        for (int c = 0; c < numChunks; ++c) {
            if (!CheckCuda(cudaEventCreateWithFlags(&g_ctx.d2hDone[d][c], cudaEventDisableTiming),
                           __FILE__, __LINE__)) {
                DestroyCudaBackend();
                return false;
            }
        }
    }

    g_ctx.initialized = true;
    return true;
}

bool RunCudaDualAllReduce(const float* dIn0, const float* dIn1,
                          float* dOut0, float* dOut1,
                          std::size_t count) {
    if (!g_ctx.initialized) {
        return false;
    }
    if (count == 0) {
        return true;
    }
    if (!dIn0 || !dIn1 || !dOut0 || !dOut1) {
        return false;
    }

    const std::size_t bytes = count * sizeof(float);
    if (bytes > g_ctx.maxBytes) {
        std::fprintf(stderr, "[CUDA Backend] tensor bytes (%zu) exceeds maxBytes (%zu)\n",
                     bytes, g_ctx.maxBytes);
        return false;
    }

    // 小包直接 1 块发完，大包按 numChunks 分块全双工流水线
    const int chunks = (count < static_cast<std::size_t>(g_ctx.numChunks) * 1024)
                           ? 1
                           : g_ctx.numChunks;
    const std::size_t baseElems = count / static_cast<std::size_t>(chunks);
    const int threads = 256;

    for (int c = 0; c < chunks; ++c) {
        const std::size_t off = static_cast<std::size_t>(c) * baseElems;
        const std::size_t chunkElems = (c + 1 == chunks) ? (count - off) : baseElems;
        const std::size_t chunkBytes = chunkElems * sizeof(float);
        const int blocks = static_cast<int>((chunkElems + threads - 1) / threads);

        // 1. 双卡各自在 d2hStream 发出第 c 块，并打完成事件
        CHECK_CUDA_RET(cudaSetDevice(0));
        CHECK_CUDA_RET(cudaMemcpyAsync(g_ctx.hostPinned[0] + off, dIn0 + off, chunkBytes,
                                       cudaMemcpyDeviceToHost, g_ctx.d2hStream[0]));
        CHECK_CUDA_RET(cudaEventRecord(g_ctx.d2hDone[0][c], g_ctx.d2hStream[0]));

        CHECK_CUDA_RET(cudaSetDevice(1));
        CHECK_CUDA_RET(cudaMemcpyAsync(g_ctx.hostPinned[1] + off, dIn1 + off, chunkBytes,
                                       cudaMemcpyDeviceToHost, g_ctx.d2hStream[1]));
        CHECK_CUDA_RET(cudaEventRecord(g_ctx.d2hDone[1][c], g_ctx.d2hStream[1]));

        // 2. 双卡各自在 h2dStream 跨卡等对端第 c 块落地，立刻 H2D + 归约
        CHECK_CUDA_RET(cudaSetDevice(0));
        CHECK_CUDA_RET(cudaStreamWaitEvent(g_ctx.h2dStream[0], g_ctx.d2hDone[1][c], 0));
        CHECK_CUDA_RET(cudaMemcpyAsync(g_ctx.dPeer[0] + off, g_ctx.hostPinned[1] + off, chunkBytes,
                                       cudaMemcpyHostToDevice, g_ctx.h2dStream[0]));
        ReduceAddKernel<<<blocks, threads, 0, g_ctx.h2dStream[0]>>>(
            dIn0 + off, g_ctx.dPeer[0] + off, dOut0 + off, chunkElems);
        CHECK_CUDA_RET(cudaGetLastError());

        CHECK_CUDA_RET(cudaSetDevice(1));
        CHECK_CUDA_RET(cudaStreamWaitEvent(g_ctx.h2dStream[1], g_ctx.d2hDone[0][c], 0));
        CHECK_CUDA_RET(cudaMemcpyAsync(g_ctx.dPeer[1] + off, g_ctx.hostPinned[0] + off, chunkBytes,
                                       cudaMemcpyHostToDevice, g_ctx.h2dStream[1]));
        ReduceAddKernel<<<blocks, threads, 0, g_ctx.h2dStream[1]>>>(
            dIn1 + off, g_ctx.dPeer[1] + off, dOut1 + off, chunkElems);
        CHECK_CUDA_RET(cudaGetLastError());
    }

    // 等双卡的归约流全部落盘后返回（供上层推进 COMPLETE_MARKER 和 head 游标）
    for (int d = 0; d < 2; ++d) {
        CHECK_CUDA_RET(cudaSetDevice(d));
        CHECK_CUDA_RET(cudaStreamSynchronize(g_ctx.h2dStream[d]));
    }
    return true;
}

void DestroyCudaBackend() {
    for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d);
        for (cudaEvent_t ev : g_ctx.d2hDone[d]) {
            if (ev) cudaEventDestroy(ev);
        }
        g_ctx.d2hDone[d].clear();
        if (g_ctx.d2hStream[d]) {
            cudaStreamDestroy(g_ctx.d2hStream[d]);
            g_ctx.d2hStream[d] = nullptr;
        }
        if (g_ctx.h2dStream[d]) {
            cudaStreamDestroy(g_ctx.h2dStream[d]);
            g_ctx.h2dStream[d] = nullptr;
        }
        if (g_ctx.dPeer[d]) {
            cudaFree(g_ctx.dPeer[d]);
            g_ctx.dPeer[d] = nullptr;
        }
        if (g_ctx.hostPinned[d]) {
            cudaFreeHost(g_ctx.hostPinned[d]);
            g_ctx.hostPinned[d] = nullptr;
        }
    }
    g_ctx.maxBytes = 0;
    g_ctx.initialized = false;
}
