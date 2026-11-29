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
    RETRYABLE_ERROR,  // 本次执行遇到临时故障，可以再次尝试
    IN_PROGRESS,
};

enum class FaultPoint {  
    NONE,                 // 正常执行
    BEFORE_EXECUTE,       // 开始求和之前失败
    AFTER_FIRST_ELEMENT   // 第一个元素的和写入两边后失败
};

enum class AllReducePhase {
    REDUCE_SCATTER,
    ALL_GATHER
};

struct AllReduceParams {
    const int* input;
    int* output;
    std::size_t count; // 表示参与AllReduce的元素个数
    ReduceOp reduceOp;
};

enum class MicroTaskType{
    REDUCE_SCATTER,
    ALL_GATHER,
    COMPLETE_MARKER  // 允许推进head
};

struct MicroTask {
    std::size_t opSeq = 0; // 记录这是第几号算子展开出来的微任务
    MicroTaskType type = MicroTaskType::REDUCE_SCATTER;
};