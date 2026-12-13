#pragma once

#include <cstddef>

// 初始化双卡 CUDA 通信后端（预分配常驻锁页内存、显存中转缓冲、多 Stream 与跨卡 Event）
bool InitCudaBackend(std::size_t maxBytes, int numChunks = 8);

// 执行双卡 FP32 AllReduce (SUM)：
// dIn0 / dOut0 位于 GPU 0 显存，dIn1 / dOut1 位于 GPU 1 显存
bool RunCudaDualAllReduce(const float* dIn0, const float* dIn1,
                          float* dOut0, float* dOut1,
                          std::size_t count);

// 释放双卡 CUDA 通信后端资源
void DestroyCudaBackend();
