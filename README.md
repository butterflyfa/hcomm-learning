# hcomm-learning

一个面向大模型分布式推理与训练（DP / TP）的轻量级集合通信库原型，参考华为 CANN **HCOMM / HCCL** 控制面架构实现，并在双卡 **RTX 3080 Ti** 上打通了真实 **CUDA 数据面后端**。

---

## 1. 整体架构

```text
┌────────────────────────────────────────────────────────────────────┐
│  Control Plane（C++17 异步调度与容错引擎）                           │
│  - include/{op_type,coll_comm,async_engine}.h                      │
│  - src/{coll_comm,async_engine}.cpp                                │
│  - 核心机制：4 游标定长环形队列 (reclaimHead/head/expand/tail)、     │
│    滑动窗口算子展开、16KB 阈值算法选择 (OneShot vs Ring)、           │
│    多线程异步提交/背压等待、OpRetry 故障重放恢复                      │
└───────────────────────────────┬────────────────────────────────────┘
                                │ BackendType::CPU / BackendType::CUDA
          ┌─────────────────────┴─────────────────────┐
          ▼                                           ▼
┌───────────────────────────────┐   ┌────────────────────────────────┐
│  CPU 模拟后端 & PyTorch 桥接   │   │  CUDA 真双卡数据面后端          │
│  - N-Rank 泛化与余数切分       │   │  - include/cuda_backend.h      │
│  - examples/dp_bridge.cpp     │   │  - src/cuda_backend.cu         │
│  - examples/dp.py             │   │  - 常驻 Pinned Memory 中转      │
│  - Windows / Linux 无卡可运行  │   │  - 双 Stream + cudaEvent 流水线 │
└───────────────────────────────┘   └────────────────────────────────┘
```

---

## 2. 目录结构

```text
hcomm-learning/
├── include/                  # 公共头文件（控制面 + CUDA 后端接口）
│   ├── op_type.h             # 算子、数据类型 (INT32/FP32)、算法策略与后端类型
│   ├── coll_comm.h           # 通信域 CollComm 与 4 游标定长环形队列
│   ├── async_engine.h        # 多线程异步引擎 AsyncEngine
│   └── cuda_backend.h        # 双卡 CUDA 通信后端接口
├── src/                      # 核心实现
│   ├── coll_comm.cpp         # 算子展开、N-Rank 执行与 OpRetry 故障恢复
│   ├── async_engine.cpp      # 后台线程、锁/条件变量背压同步
│   └── cuda_backend.cu       # 双卡非 P2P Pinned Memory + 分块全双工流水线
├── examples/                 # 示例与端到端测试
│   ├── main.cpp              # CPU 后端功能与 OpRetry 测试
│   ├── test_hcomm_cuda.cu    # AsyncEngine + OpRetry + 双卡 CUDA 端到端测试
│   ├── dp_bridge.cpp         # PyTorch 数据并行 C++ 动态库桥接
│   └── dp.py                 # PyTorch 数据并行验证脚本
└── benchmarks/               # 双卡 RTX 3080 Ti 性能基准测试
    ├── bench_vec_reduce.cu   # 单卡 float vs float4 显存带宽 Roofline 测试
    ├── bench_dual_allreduce.cu # 双卡 64MB AllReduce V0/V1/V2 演进对比
    ├── bench_tp_overlap.cu   # 双卡 TP=2 cuBLAS SGEMM + AllReduce 多流重叠
    └── bench_nccl.py         # 同环境 PyTorch + NCCL 官方通信基线
```

---

## 3. 双卡 RTX 3080 Ti 实测数据

> **测试环境**：2 × NVIDIA GeForce RTX 3080 Ti (12GB, SM 8.6, 理论显存带宽 912 GB/s)，Ubuntu 22.04，CUDA 12.4，PyTorch 2.5.1+cu124。  
> **硬件拓扑**：`GPU0 <-> GPU1 = SYS`（跨双路 CPU NUMA 节点，`p2p_0_1 = False`）。

### 3.1 单卡 CUDA Reduce Kernel 显存带宽（64MB FP32）

| Kernel 实现 | 平均耗时 | 有效显存带宽 | 峰值带宽利用率 |
| :--- | :---: | :---: | :---: |
| Scalar `float` | 0.2440 ms | **825.04 GB/s** | **90.5%** |
| Vector `float4` | 0.2447 ms | 822.59 GB/s | 90.2% |

### 3.2 双卡非 P2P（`SYS`）64MB FP32 AllReduce 优化对比

| 实现版本 | 平均耗时 | 算法带宽 (AlgBW) | 相对 V0 加速 | 相对官方 NCCL |
| :--- | :---: | :---: | :---: | :---: |
| V0: Pageable 串行中转 | 47.56 ms | 1.41 GB/s | 1.00x | 20.7% |
| V1: Pinned 锁页内存 + 双卡并发 | 10.87 ms | 6.18 GB/s | 4.38x | 90.7% |
| V2: Pinned + 8 块全双工流水线 (`cudaEvent`) | 9.74 ms | 6.89 GB/s | 4.88x | 101.2% |
| **HCOMM `AsyncEngine` + CUDA 后端（端到端）** | **9.64 ms** | **6.96 GB/s** | **4.93x** | **102.2%** |
| PyTorch 官方 NCCL (`torchrun`) | 9.85 ms | 6.81 GB/s | — | 100.0% |

### 3.3 双卡 TP=2 计算-通信多流重叠（`M=4096, K=8192, N=4096`, 输出 64MB）

| 执行模式 | 平均耗时 | 端到端加速比 | 通信延迟隐藏率 |
| :--- | :---: | :---: | :---: |
| Compute Only (`cuBLAS SGEMM`) | 10.58 ms | — | — |
| Comm Only (AllReduce) | 10.21 ms | — | — |
| Serial (GEMM → AllReduce 串行) | 19.47 ms | 1.00x | 0% |
| **Multi-Stream Overlap (4-Slice)** | **13.18 ms** | **1.48x** | **61.7%** |

---

## 4. 编译与运行

### CPU 后端（Linux / Windows MinGW）
```bash
# Linux
g++ -std=c++17 -O2 -Wall -Wextra -pthread -Iinclude \
  examples/main.cpp src/coll_comm.cpp src/async_engine.cpp -o hcomm_demo && ./hcomm_demo

# Windows (MinGW-W64)
g++ -std=c++17 -O2 -Wall -Wextra -pthread -static -Iinclude \
  examples/main.cpp src/coll_comm.cpp src/async_engine.cpp -o hcomm_demo.exe
```

### 双卡 CUDA 后端（Linux + CUDA 12）
```bash
# 1. HCOMM 控制面 + CUDA 后端端到端测试（含 OpRetry 与 64MB 吞吐）
nvcc -std=c++17 -O3 -arch=sm_86 -DHCOMM_USE_CUDA -Iinclude -Xcompiler -pthread \
  src/coll_comm.cpp src/async_engine.cpp src/cuda_backend.cu examples/test_hcomm_cuda.cu \
  -o examples/test_hcomm_cuda && ./examples/test_hcomm_cuda

# 2. 双卡 AllReduce 三阶段性能对比
nvcc -O3 -arch=sm_86 benchmarks/bench_dual_allreduce.cu -o benchmarks/bench_dual_allreduce && ./benchmarks/bench_dual_allreduce

# 3. 双卡 TP 计算-通信重叠实验
nvcc -O3 -arch=sm_86 benchmarks/bench_tp_overlap.cu -lcublas -o benchmarks/bench_tp_overlap && ./benchmarks/bench_tp_overlap

# 4. PyTorch NCCL 基线
torchrun --nproc_per_node=2 benchmarks/bench_nccl.py
```
