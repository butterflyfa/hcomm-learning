#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                 \
            return 1;                                                         \
        }                                                                     \
    } while (0)

__global__ void ReduceAdd(const float* __restrict__ a,
                          const float* __restrict__ b,
                          float* __restrict__ out,
                          size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

void SyncAll(int nGpus) {
    for (int d = 0; d < nGpus; ++d) {
        cudaSetDevice(d);
        cudaDeviceSynchronize();
    }
}

int main() {
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount < 2) {
        printf("Need at least 2 GPUs, found %d\n", deviceCount);
        return 1;
    }

    const size_t n = 16 * 1024 * 1024; // 16M floats = 64 MB per GPU
    const size_t bytes = n * sizeof(float);
    const int iters = 20;
    const int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);

    float *dIn[2], *dPeer[2], *dOut[2];
    cudaStream_t d2hStream[2], h2dStream[2];
    std::vector<float> init0(n, 1.5f), init1(n, 2.5f);

    for (int d = 0; d < 2; ++d) {
        CUDA_CHECK(cudaSetDevice(d));
        CUDA_CHECK(cudaMalloc(&dIn[d], bytes));
        CUDA_CHECK(cudaMalloc(&dPeer[d], bytes));
        CUDA_CHECK(cudaMalloc(&dOut[d], bytes));
        CUDA_CHECK(cudaStreamCreate(&d2hStream[d]));
        CUDA_CHECK(cudaStreamCreate(&h2dStream[d]));
        CUDA_CHECK(cudaMemcpy(dIn[d], (d == 0 ? init0.data() : init1.data()),
                              bytes, cudaMemcpyHostToDevice));
    }

    // ==================== V0: Pageable 串行 ====================
    std::vector<float> hostPageable0(n), hostPageable1(n);
    auto runV0 = [&]() {
        cudaSetDevice(0);
        cudaMemcpy(hostPageable0.data(), dIn[0], bytes, cudaMemcpyDeviceToHost);
        cudaSetDevice(1);
        cudaMemcpy(hostPageable1.data(), dIn[1], bytes, cudaMemcpyDeviceToHost);
        cudaSetDevice(0);
        cudaMemcpy(dPeer[0], hostPageable1.data(), bytes, cudaMemcpyHostToDevice);
        cudaSetDevice(1);
        cudaMemcpy(dPeer[1], hostPageable0.data(), bytes, cudaMemcpyHostToDevice);
        cudaSetDevice(0);
        ReduceAdd<<<blocks, threads>>>(dIn[0], dPeer[0], dOut[0], n);
        cudaSetDevice(1);
        ReduceAdd<<<blocks, threads>>>(dIn[1], dPeer[1], dOut[1], n);
        SyncAll(2);
    };
    runV0();
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) runV0();
    auto t1 = std::chrono::high_resolution_clock::now();
    double v0Ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    double v0AlgBW = (bytes / 1e9) / (v0Ms / 1e3);

    // ==================== V1: Pinned 双卡并发（半双工） ====================
    float *hostPinned0 = nullptr, *hostPinned1 = nullptr;
    CUDA_CHECK(cudaMallocHost(&hostPinned0, bytes));
    CUDA_CHECK(cudaMallocHost(&hostPinned1, bytes));

    auto runV1 = [&]() {
        cudaSetDevice(0);
        cudaMemcpyAsync(hostPinned0, dIn[0], bytes, cudaMemcpyDeviceToHost, d2hStream[0]);
        cudaSetDevice(1);
        cudaMemcpyAsync(hostPinned1, dIn[1], bytes, cudaMemcpyDeviceToHost, d2hStream[1]);
        cudaSetDevice(0);
        cudaStreamSynchronize(d2hStream[0]);
        cudaSetDevice(1);
        cudaStreamSynchronize(d2hStream[1]);

        cudaSetDevice(0);
        cudaMemcpyAsync(dPeer[0], hostPinned1, bytes, cudaMemcpyHostToDevice, h2dStream[0]);
        ReduceAdd<<<blocks, threads, 0, h2dStream[0]>>>(dIn[0], dPeer[0], dOut[0], n);
        cudaSetDevice(1);
        cudaMemcpyAsync(dPeer[1], hostPinned0, bytes, cudaMemcpyHostToDevice, h2dStream[1]);
        ReduceAdd<<<blocks, threads, 0, h2dStream[1]>>>(dIn[1], dPeer[1], dOut[1], n);
        SyncAll(2);
    };
    runV1();
    auto t2 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) runV1();
    auto t3 = std::chrono::high_resolution_clock::now();
    double v1Ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / iters;
    double v1AlgBW = (bytes / 1e9) / (v1Ms / 1e3);

    // ==================== V2: Pinned + 分块全双工流水线 ====================
    const int numChunks = 8;
    const size_t chunkElems = n / numChunks;
    const size_t chunkBytes = chunkElems * sizeof(float);
    const int chunkBlocks = static_cast<int>((chunkElems + threads - 1) / threads);

    cudaEvent_t d2hDone[2][numChunks];
    for (int d = 0; d < 2; ++d) {
        CUDA_CHECK(cudaSetDevice(d));
        for (int c = 0; c < numChunks; ++c) {
            CUDA_CHECK(cudaEventCreateWithFlags(&d2hDone[d][c], cudaEventDisableTiming));
        }
    }

    auto runV2 = [&]() {
        for (int c = 0; c < numChunks; ++c) {
            size_t off = c * chunkElems;

            // 两张卡各自在 d2hStream 发出第 c 块，并打上完成事件
            cudaSetDevice(0);
            cudaMemcpyAsync(hostPinned0 + off, dIn[0] + off, chunkBytes,
                            cudaMemcpyDeviceToHost, d2hStream[0]);
            cudaEventRecord(d2hDone[0][c], d2hStream[0]);

            cudaSetDevice(1);
            cudaMemcpyAsync(hostPinned1 + off, dIn[1] + off, chunkBytes,
                            cudaMemcpyDeviceToHost, d2hStream[1]);
            cudaEventRecord(d2hDone[1][c], d2hStream[1]);

            // 两张卡各自在 h2dStream 上跨卡等对端第 c 块落地，立刻 H2D + 归约
            cudaSetDevice(0);
            cudaStreamWaitEvent(h2dStream[0], d2hDone[1][c], 0);
            cudaMemcpyAsync(dPeer[0] + off, hostPinned1 + off, chunkBytes,
                            cudaMemcpyHostToDevice, h2dStream[0]);
            ReduceAdd<<<chunkBlocks, threads, 0, h2dStream[0]>>>(
                dIn[0] + off, dPeer[0] + off, dOut[0] + off, chunkElems);

            cudaSetDevice(1);
            cudaStreamWaitEvent(h2dStream[1], d2hDone[0][c], 0);
            cudaMemcpyAsync(dPeer[1] + off, hostPinned0 + off, chunkBytes,
                            cudaMemcpyHostToDevice, h2dStream[1]);
            ReduceAdd<<<chunkBlocks, threads, 0, h2dStream[1]>>>(
                dIn[1] + off, dPeer[1] + off, dOut[1] + off, chunkElems);
        }
        SyncAll(2);
    };

    runV2(); // warmup
    auto t4 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) runV2();
    auto t5 = std::chrono::high_resolution_clock::now();
    double v2Ms = std::chrono::duration<double, std::milli>(t5 - t4).count() / iters;
    double v2AlgBW = (bytes / 1e9) / (v2Ms / 1e3);

    // 校验 V2 结果
    std::vector<float> check0(n), check1(n);
    cudaSetDevice(0);
    cudaMemcpy(check0.data(), dOut[0], bytes, cudaMemcpyDeviceToHost);
    cudaSetDevice(1);
    cudaMemcpy(check1.data(), dOut[1], bytes, cudaMemcpyDeviceToHost);
    bool ok = (std::fabs(check0[0] - 4.0f) < 1e-5f &&
               std::fabs(check0[n - 1] - 4.0f) < 1e-5f &&
               std::fabs(check1[0] - 4.0f) < 1e-5f &&
               std::fabs(check1[n - 1] - 4.0f) < 1e-5f);

    printf("Check: %s (Tensor = 64 MB x 2 GPUs, chunks=%d)\n", ok ? "PASS" : "FAIL", numChunks);
    printf("[V0 Pageable Serial  ] avg=%6.2f ms | AlgBW=%5.2f GB/s\n", v0Ms, v0AlgBW);
    printf("[V1 Pinned Concurrent] avg=%6.2f ms | AlgBW=%5.2f GB/s | vs V0=%.2fx\n",
           v1Ms, v1AlgBW, v0Ms / v1Ms);
    printf("[V2 Chunked Pipeline ] avg=%6.2f ms | AlgBW=%5.2f GB/s | vs V0=%.2fx | vs V1=%.2fx\n",
           v2Ms, v2AlgBW, v0Ms / v2Ms, v1Ms / v2Ms);

    for (int d = 0; d < 2; ++d) {
        CUDA_CHECK(cudaSetDevice(d));
        for (int c = 0; c < numChunks; ++c) cudaEventDestroy(d2hDone[d][c]);
        cudaStreamDestroy(d2hStream[d]);
        cudaStreamDestroy(h2dStream[d]);
        cudaFree(dIn[d]);
        cudaFree(dPeer[d]);
        cudaFree(dOut[d]);
    }
    cudaFreeHost(hostPinned0);
    cudaFreeHost(hostPinned1);
    return 0;
}
