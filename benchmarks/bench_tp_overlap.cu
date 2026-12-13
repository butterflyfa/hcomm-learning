#include <cublas_v2.h>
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

#define CUBLAS_CHECK(call)                                                    \
    do {                                                                      \
        cublasStatus_t st = (call);                                           \
        if (st != CUBLAS_STATUS_SUCCESS) {                                    \
            fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__,\
                    static_cast<int>(st));                                    \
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

void SyncAll() {
    for (int d = 0; d < 2; ++d) {
        cudaSetDevice(d);
        cudaDeviceSynchronize();
    }
}

int main() {
    // 模拟 TP=2 的一层大矩阵乘 Y[M,N] = X[M,K] * W[K,N] + AllReduce(Y)
    const int M = 4096;
    const int N = 4096;
    const int K = 8192;
    const size_t elemsA = static_cast<size_t>(M) * K;
    const size_t elemsB = static_cast<size_t>(K) * N;
    const size_t elemsC = static_cast<size_t>(M) * N; // 16M floats = 64 MB
    const size_t bytesC = elemsC * sizeof(float);

    const int numSlices = 4; // 切成 4 个 micro-batch 重叠
    const int sliceM = M / numSlices;
    const size_t sliceElems = static_cast<size_t>(sliceM) * N;
    const size_t sliceBytes = sliceElems * sizeof(float);

    const int threads = 256;
    const int sliceBlocks = static_cast<int>((sliceElems + threads - 1) / threads);
    const int iters = 15;
    const float alpha = 1.0f, beta = 0.0f;

    float *dA[2], *dB[2], *dC[2], *dPeer[2], *dOut[2];
    cudaStream_t computeStream[2], d2hStream[2], h2dStream[2];
    cublasHandle_t cublas[2];
    cudaEvent_t gemmDone[2][numSlices], d2hDone[2][numSlices];

    std::vector<float> hA(elemsA, 1.0f);
    std::vector<float> hB0(elemsB, 0.001f); // GPU0 GEMM 输出 = 8192 * 0.001 = 8.192
    std::vector<float> hB1(elemsB, 0.002f); // GPU1 GEMM 输出 = 8192 * 0.002 = 16.384
                                            // AllReduce 后期望 = 24.576

    for (int d = 0; d < 2; ++d) {
        CUDA_CHECK(cudaSetDevice(d));
        CUDA_CHECK(cudaMalloc(&dA[d], elemsA * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dB[d], elemsB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dC[d], bytesC));
        CUDA_CHECK(cudaMalloc(&dPeer[d], bytesC));
        CUDA_CHECK(cudaMalloc(&dOut[d], bytesC));

        CUDA_CHECK(cudaMemcpy(dA[d], hA.data(), elemsA * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB[d], (d == 0 ? hB0.data() : hB1.data()),
                              elemsB * sizeof(float), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaStreamCreate(&computeStream[d]));
        CUDA_CHECK(cudaStreamCreate(&d2hStream[d]));
        CUDA_CHECK(cudaStreamCreate(&h2dStream[d]));
        CUBLAS_CHECK(cublasCreate(&cublas[d]));
        CUBLAS_CHECK(cublasSetStream(cublas[d], computeStream[d]));

        for (int s = 0; s < numSlices; ++s) {
            CUDA_CHECK(cudaEventCreateWithFlags(&gemmDone[d][s], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&d2hDone[d][s], cudaEventDisableTiming));
        }
    }

    float *hostPinned[2];
    CUDA_CHECK(cudaMallocHost(&hostPinned[0], bytesC));
    CUDA_CHECK(cudaMallocHost(&hostPinned[1], bytesC));

    // Row-major C[m, N] = A[m, K] * B[K, N]
    // 等价于 cuBLAS column-major: C^T[N, m] = B^T[N, K] * A^T[K, m]
    auto launchGemmSlice = [&](int d, int rowOff, int rows) {
        cudaSetDevice(d);
        cublasSgemm(cublas[d], CUBLAS_OP_N, CUBLAS_OP_N,
                    N, rows, K, &alpha,
                    dB[d], N,
                    dA[d] + static_cast<size_t>(rowOff) * K, K,
                    &beta,
                    dC[d] + static_cast<size_t>(rowOff) * N, N);
    };

    // 1. 纯计算基线（GEMM Only）
    auto runComputeOnly = [&]() {
        launchGemmSlice(0, 0, M);
        launchGemmSlice(1, 0, M);
        SyncAll();
    };
    runComputeOnly();
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) runComputeOnly();
    auto t1 = std::chrono::high_resolution_clock::now();
    double computeMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

    // 2. 纯通信基线（V2 AllReduce Only）
    auto runCommOnly = [&]() {
        for (int s = 0; s < numSlices; ++s) {
            size_t off = s * sliceElems;
            cudaSetDevice(0);
            cudaMemcpyAsync(hostPinned[0] + off, dC[0] + off, sliceBytes, cudaMemcpyDeviceToHost, d2hStream[0]);
            cudaEventRecord(d2hDone[0][s], d2hStream[0]);
            cudaSetDevice(1);
            cudaMemcpyAsync(hostPinned[1] + off, dC[1] + off, sliceBytes, cudaMemcpyDeviceToHost, d2hStream[1]);
            cudaEventRecord(d2hDone[1][s], d2hStream[1]);

            cudaSetDevice(0);
            cudaStreamWaitEvent(h2dStream[0], d2hDone[1][s], 0);
            cudaMemcpyAsync(dPeer[0] + off, hostPinned[1] + off, sliceBytes, cudaMemcpyHostToDevice, h2dStream[0]);
            ReduceAdd<<<sliceBlocks, threads, 0, h2dStream[0]>>>(dC[0] + off, dPeer[0] + off, dOut[0] + off, sliceElems);

            cudaSetDevice(1);
            cudaStreamWaitEvent(h2dStream[1], d2hDone[0][s], 0);
            cudaMemcpyAsync(dPeer[1] + off, hostPinned[0] + off, sliceBytes, cudaMemcpyHostToDevice, h2dStream[1]);
            ReduceAdd<<<sliceBlocks, threads, 0, h2dStream[1]>>>(dC[1] + off, dPeer[1] + off, dOut[1] + off, sliceElems);
        }
        SyncAll();
    };
    runCommOnly();
    auto t2 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) runCommOnly();
    auto t3 = std::chrono::high_resolution_clock::now();
    double commMs = std::chrono::duration<double, std::milli>(t3 - t2).count() / iters;

    // 3. 串行版（先算完整个 GEMM，再做整个 AllReduce）
    auto runSerial = [&]() {
        runComputeOnly();
        runCommOnly();
    };
    runSerial();
    auto t4 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) runSerial();
    auto t5 = std::chrono::high_resolution_clock::now();
    double serialMs = std::chrono::duration<double, std::milli>(t5 - t4).count() / iters;

    // 4. 多流计算-通信重叠版（算第 s+1 份的同时，后台传第 s 份！）
    auto runOverlap = [&]() {
        for (int s = 0; s < numSlices; ++s) {
            int rowOff = s * sliceM;
            size_t off = s * sliceElems;

            // 1) computeStream 算第 s 份 GEMM，并打标记
            launchGemmSlice(0, rowOff, sliceM);
            cudaEventRecord(gemmDone[0][s], computeStream[0]);
            launchGemmSlice(1, rowOff, sliceM);
            cudaEventRecord(gemmDone[1][s], computeStream[1]);

            // 2) d2hStream 等第 s 份 GEMM 一完，立刻发往锁页内存
            cudaSetDevice(0);
            cudaStreamWaitEvent(d2hStream[0], gemmDone[0][s], 0);
            cudaMemcpyAsync(hostPinned[0] + off, dC[0] + off, sliceBytes, cudaMemcpyDeviceToHost, d2hStream[0]);
            cudaEventRecord(d2hDone[0][s], d2hStream[0]);

            cudaSetDevice(1);
            cudaStreamWaitEvent(d2hStream[1], gemmDone[1][s], 0);
            cudaMemcpyAsync(hostPinned[1] + off, dC[1] + off, sliceBytes, cudaMemcpyDeviceToHost, d2hStream[1]);
            cudaEventRecord(d2hDone[1][s], d2hStream[1]);

            // 3) h2dStream 等对端第 s 份到达 + 本地 GEMM 完成，立刻 H2D + 归约
            cudaSetDevice(0);
            cudaStreamWaitEvent(h2dStream[0], d2hDone[1][s], 0);
            cudaStreamWaitEvent(h2dStream[0], gemmDone[0][s], 0);
            cudaMemcpyAsync(dPeer[0] + off, hostPinned[1] + off, sliceBytes, cudaMemcpyHostToDevice, h2dStream[0]);
            ReduceAdd<<<sliceBlocks, threads, 0, h2dStream[0]>>>(dC[0] + off, dPeer[0] + off, dOut[0] + off, sliceElems);

            cudaSetDevice(1);
            cudaStreamWaitEvent(h2dStream[1], d2hDone[0][s], 0);
            cudaStreamWaitEvent(h2dStream[1], gemmDone[1][s], 0);
            cudaMemcpyAsync(dPeer[1] + off, hostPinned[0] + off, sliceBytes, cudaMemcpyHostToDevice, h2dStream[1]);
            ReduceAdd<<<sliceBlocks, threads, 0, h2dStream[1]>>>(dC[1] + off, dPeer[1] + off, dOut[1] + off, sliceElems);
        }
        SyncAll();
    };
    runOverlap();
    auto t6 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) runOverlap();
    auto t7 = std::chrono::high_resolution_clock::now();
    double overlapMs = std::chrono::duration<double, std::milli>(t7 - t6).count() / iters;

    // 校验数值是否正确（期望 24.576）
    std::vector<float> check0(elemsC), check1(elemsC);
    cudaSetDevice(0);
    cudaMemcpy(check0.data(), dOut[0], bytesC, cudaMemcpyDeviceToHost);
    cudaSetDevice(1);
    cudaMemcpy(check1.data(), dOut[1], bytesC, cudaMemcpyDeviceToHost);
    bool ok = (std::fabs(check0[0] - 24.576f) < 1e-2f &&
               std::fabs(check0[elemsC - 1] - 24.576f) < 1e-2f &&
               std::fabs(check1[0] - 24.576f) < 1e-2f &&
               std::fabs(check1[elemsC - 1] - 24.576f) < 1e-2f);

    double hiddenPct = (serialMs - overlapMs) / commMs * 100.0;
    printf("Check: %s (expected=24.576, gpu0=%.3f, gpu1=%.3f)\n",
           ok ? "PASS" : "FAIL", check0[0], check1[elemsC - 1]);
    printf("[1. Compute Only (GEMM) ] %6.2f ms\n", computeMs);
    printf("[2. Comm Only (AllRed.) ] %6.2f ms\n", commMs);
    printf("[3. Serial (No Overlap) ] %6.2f ms\n", serialMs);
    printf("[4. Overlap (%d-Slice)   ] %6.2f ms | speedup=%.2fx | comm hidden=%.1f%%\n",
           numSlices, overlapMs, serialMs / overlapMs, hiddenPct);

    for (int d = 0; d < 2; ++d) {
        CUDA_CHECK(cudaSetDevice(d));
        for (int s = 0; s < numSlices; ++s) {
            cudaEventDestroy(gemmDone[d][s]);
            cudaEventDestroy(d2hDone[d][s]);
        }
        cublasDestroy(cublas[d]);
        cudaStreamDestroy(computeStream[d]);
        cudaStreamDestroy(d2hStream[d]);
        cudaStreamDestroy(h2dStream[d]);
        cudaFree(dA[d]);
        cudaFree(dB[d]);
        cudaFree(dC[d]);
        cudaFree(dPeer[d]);
        cudaFree(dOut[d]);
    }
    cudaFreeHost(hostPinned[0]);
    cudaFreeHost(hostPinned[1]);
    return 0;
}
