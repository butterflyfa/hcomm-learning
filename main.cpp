#include <iostream>
#include "async_engine.h"
#include "coll_comm.h"

int main() {
    CollComm rank0, rank1;
    InitComm({"tp_group", 0, 2, 4, true}, rank0);
    InitComm({"tp_group", 1, 2, 4, true}, rank1);

    int in0[3][4] = {{1, 2, 3, 4}, {10, 20, 30, 40}, {100, 200, 300, 400}};
    int in1[3][4] = {{1, 1, 1, 1}, {2, 2, 2, 2},     {3, 3, 3, 3}};
    int out0[3][4] = {};
    int out1[3][4] = {};

    for (int i = 0; i < 3; ++i) {
        SubmitAllReduce(rank0, {in0[i], out0[i], 4, ReduceOp::SUM});
        SubmitAllReduce(rank1, {in1[i], out1[i], 4, ReduceOp::SUM});
    }

    bool failOnce = true; // 模拟执行途中发生一次网络闪断
    if (!RunCommEngine(rank0, rank1, failOnce)) {
        std::cout << "Engine failed!\n";
        return 1;
    }

    std::cout << "Completed ops: " << rank0.head
              << " | Retry count: " << rank0.retryCount
              << " | Last output: "
              << out0[2][0] << ", " << out0[2][1] << ", "
              << out0[2][2] << ", " << out0[2][3] << '\n';
    return 0;
}
