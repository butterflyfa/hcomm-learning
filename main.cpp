#include <iostream>
#include "async_engine.h"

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