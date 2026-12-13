#include <iostream>
#include "async_engine.h"
#include <chrono>
#include <vector>

void RunBenchmark() {
    constexpr int N = 4; // 4张卡
    // ---------- 指标 A：测“主线程异步提交延迟”（队列容量8，发4个8MB算子，绝不队满） ----------
    {
        constexpr std::size_t kCount = 2 * 1000 * 1000; // 200万 float = 8 MB / 卡
        std::vector<CollComm> comms(N);
        std::vector<CollComm*> ranks;

        for (int r = 0; r < N; ++r) {
        InitComm({"bench_a", r, N, 8, true}, comms[r]);
        ranks.push_back(&comms[r]);
        }
        std::vector<std::vector<float>> in(N, std::vector<float>(kCount, 1.0f));
        std::vector<std::vector<float>> out(N, std::vector<float>(kCount, 0.0f));

        AsyncEngine eng;
        StartAsyncEngine(eng, ranks);

        std::vector<AllReduceParams> params;
        for (int r = 0; r < N; ++r) {
        params.emplace_back(in[r].data(), out[r].data(), kCount, ReduceOp::SUM);
        }
        
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 4; ++i) {
        AsyncSubmitAllReduce(eng, params);
        }
        auto t1 = std::chrono::steady_clock::now(); // 把数据加入队列
        WaitAllCompleted(eng);
        auto t2 = std::chrono::steady_clock::now(); // 数据算完后
        StopAsyncEngine(eng);

        auto submitUs = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
        auto totalMs  = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t0).count();
        std::cout << "[指标A - 4卡x8MB 连续提交4单] 主线程提交耗时 = " << submitUs
                    << " us | 全部算完总耗时 = " << totalMs << " ms\n";
    }

    // ---------- 指标 B：测“4卡x16MB 归约吞吐”（分别测 ONESHOT 和 RING 跑 10 轮） ----------
    
    auto benchAlgo = [&](const char* name, AllReduceAlgo algo){
        constexpr std::size_t kCount = 4 * 1000 * 1000;
        constexpr int kIters = 10;
        std::vector<CollComm> comms(N);
        std::vector<CollComm*> ranks;
        for (int r = 0; r < N; ++r) {
        InitComm({"bench_b", r, N, 4, true}, comms[r]);
        ranks.push_back(&comms[r]);
        }
        
        std::vector<std::vector<float>> in(N, std::vector<float>(kCount, 1.0f));
        std::vector<std::vector<float>> out(N, std::vector<float>(kCount, 0.0f));

        AsyncEngine eng;
        StartAsyncEngine(eng, ranks);

        std::vector<AllReduceParams> params;

        for (int r = 0; r < N; ++r) {
            AllReduceParams p(in[r].data(), out[r].data(), kCount, ReduceOp::SUM);
            p.algo = algo;
            params.push_back(p);
        }

        auto t0 = std::chrono::steady_clock::now();

        for (int i = 0; i < kIters; ++i) {
            AsyncSubmitAllReduce(eng, params);
        }

        WaitAllCompleted(eng);
        auto t1 = std::chrono::steady_clock::now();
        StopAsyncEngine(eng);

        double avgMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
        double algBwGBs = (double(kCount) * sizeof(float) / 1e9) / (avgMs / 1e3);
        std::cout << "[指标B - " << name << " 4卡x16MB] 平均单次耗时 = " << avgMs
                  << " ms | 算法带宽 = " << algBwGBs << " GB/s\n";

    };
    
    benchAlgo("ONESHOT", AllReduceAlgo::ONESHOT);
    benchAlgo("RING   ", AllReduceAlgo::RING);
}


int main() {
    CollComm rank0, rank1;
    if (!InitComm({"tp_group", 0, 2, 2, true}, rank0) ||
        !InitComm({"tp_group", 1, 2, 2, true}, rank1)) {
        std::cerr << "Init failed\n";
        return 1;
    }

    int in0[3][4] = {
        {1, 2, 3, 4},
        {10, 20, 30, 40},
        {100, 200, 300, 400}
    };
    int in1[3][4] = {
        {1, 1, 1, 1},
        {2, 2, 2, 2},
        {3, 3, 3, 3}
    };
    int out0[3][4] = {};
    int out1[3][4] = {};

    // 放在通信域和数据之后声明，退出时引擎会先析构
    AsyncEngine eng;
    eng.injectFaultOnce = true; // 在线程启动前设置故障注入

    // 1. 启动后台线程
    if (!StartAsyncEngine(eng, rank0, rank1)) {
        std::cerr << "Start failed\n";
        return 1;
    }

    // 2. 提交任务，worker 在后台执行
    for (int i = 0; i < 3; ++i) {
        if (!AsyncSubmitAllReduce(
                eng,
                {in0[i], out0[i], 4, ReduceOp::SUM},
                {in1[i], out1[i], 4, ReduceOp::SUM})) {
            std::cerr << "Submit failed\n";
            return 1;
        }
    }

    // 3. 等待全部任务完成
    if (!WaitAllCompleted(eng)) {
        std::cerr << "Execution failed\n";
        return 1;
    }

    // 4. 停止并回收后台线程
    StopAsyncEngine(eng);

    // 5. 检查两个 rank 的全部输出
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 4; ++j) {
            const int expected = in0[i][j] + in1[i][j];
            if (out0[i][j] != expected || out1[i][j] != expected) {
                std::cerr << "Result mismatch\n";
                return 1;
            }
        }
    }

    std::cout << "Completed ops: " << rank0.head
              << " | Retry count: " << rank0.retryCount
              << " | All results correct\n";

    return 0;
}