#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cmath>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                 \
            return 1;                                                         \
        }                                                                     \
    } while (0)

__global__ void ReduceScalar(const float* __restrict__ a,
                             const float* __restrict__ b,
                             float* __restrict__ out,
                             size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

__global__ void ReduceFloat4(const float* __restrict__ a,
                             const float* __restrict__ b,
                             float* __restrict__ out,
                             size_t n) {
    size_t vecN = n / 4;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < vecN) {
        const float4 va = reinterpret_cast<const float4*>(a)[idx];
        const float4 vb = reinterpret_cast<const float4*>(b)[idx];
        float4 vc;
        vc.x = va.x + vb.x;
        vc.y = va.y + vb.y;
        vc.z = va.z + vb.z;
        vc.w = va.w + vb.w;
        reinterpret_cast<float4*>(out)[idx] = vc;
    }
    size_t tailStart = vecN * 4;
    if (idx == 0) {
        for (size_t i = tailStart; i < n; ++i) {
            out[i] = a[i] + b[i];
        }
    }
}

int main() {
    const size_t n = 16 * 1024 * 1024; // 16M floats = 64 MB
    const size_t bytes = n * sizeof(float);
    const int iters = 100;

    std::vector<float> hA(n, 1.5f), hB(n, 2.5f), hOut(n, 0.0f);
    float *dA = nullptr, *dB = nullptr, *dOut = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dOut, bytes));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    const int threads = 256;

    // 1. 测标量版
    int blocksScalar = static_cast<int>((n + threads - 1) / threads);
    ReduceScalar<<<blocksScalar, threads>>>(dA, dB, dOut, n);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        ReduceScalar<<<blocksScalar, threads>>>(dA, dB, dOut, n);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float scalarMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&scalarMs, start, stop));
    scalarMs /= iters;
    double scalarGBs = (3.0 * bytes / 1e9) / (scalarMs / 1e3);

    // 2. 测 float4 向量化版
    int blocksVec = static_cast<int>(((n / 4) + threads - 1) / threads);
    ReduceFloat4<<<blocksVec, threads>>>(dA, dB, dOut, n);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        ReduceFloat4<<<blocksVec, threads>>>(dA, dB, dOut, n);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float vecMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&vecMs, start, stop));
    vecMs /= iters;
    double vecGBs = (3.0 * bytes / 1e9) / (vecMs / 1e3);

    CUDA_CHECK(cudaMemcpy(hOut.data(), dOut, bytes, cudaMemcpyDeviceToHost));
    bool ok = (std::fabs(hOut[0] - 4.0f) < 1e-5f && std::fabs(hOut[n - 1] - 4.0f) < 1e-5f);

    printf("Check: %s\n", ok ? "PASS" : "FAIL");
    printf("[Scalar float ] avg=%.4f ms | BW=%.2f GB/s\n", scalarMs, scalarGBs);
    printf("[Vector float4] avg=%.4f ms | BW=%.2f GB/s | speedup=%.2fx\n",
           vecMs, vecGBs, scalarMs / vecMs);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dOut);
    return 0;
}
