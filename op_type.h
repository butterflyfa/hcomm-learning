#pragma once

#include <cstddef>

enum class OpType {
    BROADCAST,
    ALLGATHER,
    ALLREDUCE
};

enum class ReduceOp {
    SUM,
    MAX
};

enum class ProgressResult {
    WAITING,
    COMPLETED,
    ERROR,
    RETRYABLE_ERROR, // 本次执行遇到临时故障，可走 OpRetry 重放恢复
    IN_PROGRESS
};

enum class DataType {
    INT32, 
    FP32
};

enum class AllReducePhase {
    REDUCE_SCATTER,
    ALL_GATHER
};

struct AllReduceParams {
    const void* input = nullptr;
    void* output = nullptr;
    std::size_t count = 0; // 参与 AllReduce 的元素个数
    ReduceOp reduceOp = ReduceOp::SUM;
    DataType dataType = DataType::INT32;

    AllReduceParams() = default;
    AllReduceParams(const int* in, int* out, std::size_t n,ReduceOp op = ReduceOp::SUM):
    input(in), output(out), count(n), reduceOp(op), dataType(DataType::INT32) {}

    AllReduceParams(const float* in, float* out, std::size_t n,ReduceOp op = ReduceOp::SUM):
    input(in), output(out), count(n), reduceOp(op), dataType(DataType::FP32) {}

};

enum class MicroTaskType {
    REDUCE_SCATTER,
    ALL_GATHER,
    COMPLETE_MARKER // 完成打卡指令：执行到此处才推进 head
};

struct MicroTask {
    std::size_t opSeq = 0; // 记录由第几号算子展开生成
    MicroTaskType type = MicroTaskType::REDUCE_SCATTER;
};
