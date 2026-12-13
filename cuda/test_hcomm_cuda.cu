#include "../async_engine.h"
#include "../coll_comm.h"
#include "cuda_backend.h"

#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,       \
                         __LINE__, cudaGetErrorString(err));                  \
            return 1;                                                         \
        }                                                                     \
    } while (0)

struct DualGpuTensor {
    std::size_t count = 0;
    float* dIn[2] = {nullptr, nullptr};
    float* dOut[2] = {nullptr, nullptr};

    bool AllocAndInit(std::size_t n, float v0, float v1) {
        count = n;
        const std::size_t bytes = n * sizeof(float);
        std::vector<float> h0(n, v0), h1(n, v1);
        for (int d = 0; d < 2; ++d) {
            if (cudaSetDevice(d) != cudaSuccess ||
                cudaMalloc(&dIn[d], bytes) != cudaSuccess ||
                cudaMalloc(&dOut[d], bytes) != cudaSuccess ||
                cudaMemcpy(dIn[d], (d == 0 ? h0.data() : h1.data()),
                           bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                return false;
            }
        }
        return true;
    }

    bool Verify(float expected) const {
        const std::size_t bytes = count * sizeof(float);
        std::vector<float> h(count);
        for (int d = 0; d < 2; ++d) {
            if (cudaSetDevice(d) != cudaSuccess ||
                cudaMemcpy(h.data(), dOut[d], bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                return false;
            }
            if (std::fabs(h[0] - expected) > 1e-4f ||
                std::fabs(h[count / 2] - expected) > 1e-4f ||
                std::fabs(h[count - 1] - expected) > 1e-4f) {
                return false;
            }
        }
        return true;
    }

    void Free() {
        for (int d = 0; d < 2; ++d) {
            cudaSetDevice(d);
            if (dIn[d]) { cudaFree(dIn[d]); dIn[d] = nullptr; }
            if (dOut[d]) { cudaFree(dOut[d]); dOut[d] = nullptr; }
        }
    }
};

int main() {
    const std::size_t maxCount = 16 * 1024 * 1024; // 64 MB FP32
    const std::size_t maxBytes = maxCount * sizeof(float);

    if (!InitCudaBackend(maxBytes, 8)) {
        std::printf("InitCudaBackend failed\n");
        return 1;
    }

    // 1. 初始化带 CUDA 后端的双卡通信域
    CommConfig cfg0{"tp_gpu_group", 0, 2, 4, true, BackendType::CUDA};
    CommConfig cfg1{"tp_gpu_group", 1, 2, 4, true, BackendType::CUDA};
    CollComm rank0, rank1;
    if (!InitComm(cfg0, rank0) || !InitComm(cfg1, rank1)) {
        std::printf("InitComm failed\n");
        DestroyCudaBackend();
        return 1;
    }

    // 2. 启动 AsyncEngine，并故意注入 1 次故障验证 OpRetry
    AsyncEngine eng;
    eng.injectFaultOnce = true;
    if (!StartAsyncEngine(eng, rank0, rank1, 3)) {
        std::printf("StartAsyncEngine failed\n");
        DestroyCudaBackend();
        return 1;
    }

    // 3. 在双卡显存上准备 3 个不同大小的真实张量（16KB / 4MB / 64MB）
    DualGpuTensor tSmall, tMid, tLarge;
    if (!tSmall.AllocAndInit(4 * 1024, 1.0f, 2.0f) ||
        !tMid.AllocAndInit(1024 * 1024, 3.5f, 4.5f) ||
        !tLarge.AllocAndInit(maxCount, 1.5f, 2.5f)) {
        std::printf("GPU tensor alloc failed\n");
        StopAsyncEngine(eng);
        DestroyCudaBackend();
        return 1;
    }

    auto submitPair = [&](const DualGpuTensor& t) {
        AllReduceParams p0(t.dIn[0], t.dOut[0], t.count, ReduceOp::SUM);
        AllReduceParams p1(t.dIn[1], t.dOut[1], t.count, ReduceOp::SUM);
        return AsyncSubmitAllReduce(eng, p0, p1);
    };

    if (!submitPair(tSmall) || !submitPair(tMid) || !submitPair(tLarge)) {
        std::printf("AsyncSubmitAllReduce failed\n");
        StopAsyncEngine(eng);
        tSmall.Free(); tMid.Free(); tLarge.Free();
        DestroyCudaBackend();
        return 1;
    }

    if (!WaitAllCompleted(eng)) {
        std::printf("WaitAllCompleted failed\n");
        StopAsyncEngine(eng);
        tSmall.Free(); tMid.Free(); tLarge.Free();
        DestroyCudaBackend();
        return 1;
    }

    const bool ok = tSmall.Verify(3.0f) && tMid.Verify(8.0f) && tLarge.Verify(4.0f);
    std::printf("[Functional + OpRetry] Check: %s | Completed ops: %zu | Retry count: %zu\n",
                ok ? "PASS" : "FAIL", rank0.head, rank0.retryCount);

    // 4. 端到端吞吐测试：通过 AsyncEngine 连续提交 20 次 64MB 双卡 AllReduce
    const int iters = 20;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) {
        if (!submitPair(tLarge)) {
            std::printf("Bench submit failed at iter %d\n", i);
            break;
        }
    }
    WaitAllCompleted(eng);
    auto t1 = std::chrono::high_resolution_clock::now();

    double avgMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    double algBW = (maxBytes / 1e9) / (avgMs / 1e3);
    std::printf("[HCOMM AsyncEngine + CUDA Backend 64MB] avg=%.2f ms | AlgBW=%.2f GB/s\n",
                avgMs, algBW);

    StopAsyncEngine(eng);
    tSmall.Free();
    tMid.Free();
    tLarge.Free();
    DestroyCudaBackend();
    return ok ? 0 : 1;
}
