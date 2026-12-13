#pragma once

#include <variant>
#include <cstddef>
#include <deque>
#include <optional>
#include <string>
#include <vector>
#include "op_type.h"

// ----------------- 算子记录 ------------------
class OpRecord { // 表示某个 rank 的一次具体算子提交记录
public:
    OpRecord() = default;
    explicit OpRecord(const std::string& name) : name(name) {}

    std::string name;
    OpType type = OpType::ALLREDUCE;
    std::optional<AllReduceParams> allReduceParams; // 做Allreduce的参数,不存数据
    AllReducePhase phase = AllReducePhase::REDUCE_SCATTER;
    std::variant<std::vector<int>, std::vector<float>> reducedPart; // ReduceScatter 阶段暂存的归约结果
    std::size_t retainCount = 0;  // 保留引用计数：>0 时禁止槽位被回收覆盖
};

// ----------------- 通信域 ------------------
struct CommConfig {
    std::string group;               // 通信域名称
    int myRank = 0;                  // 当前卡在通信域内的编号
    int rankSize = 0;                // 通信域总卡数
    std::size_t queueCapacity = 0;   // 环形队列容量
    bool asyncSubmitEnabled = false; // 是否开启异步提交模式
    BackendType backend = BackendType::CPU; // 数据面执行后端：默认 CPU 模拟，可切 CUDA 真双卡
};

struct CollComm { // 单个 rank 本地持有的通信域状态
    CommConfig config{};
    std::vector<OpRecord> opQueue;    // 定长环形算子队列，下标用 pos % opQueue.size()
    std::deque<MicroTask> taskStream; // 模拟底层硬件执行流（SQ / CUDA Stream）

    std::size_t reclaimHead = 0;      // 已擦除回收、可供新算子复用的边界
    std::size_t head = 0;             // 已确认执行完成的边界
    std::size_t expand = 0;           // 已展开进硬件流的边界
    std::size_t tail = 0;             // 下一次入队写入的位置

    bool ready = false;               // 是否已完成初始化
    bool stopLaunch = false;          // 为 true 时禁止继续展开新任务
    std::size_t retryCount = 0;       // 累计触发故障重放的次数

    bool GetAsyncConfig(bool& enabled, std::size_t& capacity) const;
};

bool InitComm(const CommConfig& config, CollComm& comm);
bool SubmitAllReduce(CollComm& comm, const AllReduceParams& params);
bool TryUnfoldNext(CollComm& comm);
ProgressResult StepTaskStream(CollComm& rank0, CollComm& rank1, bool& failOnAllGather);
bool RecoverFromFault(CollComm& rank0, CollComm& rank1);
ProgressResult StepTaskStream(const std::vector<CollComm*>& ranks, bool& failOnAllGather);
bool RecoverFromFault(const std::vector<CollComm*>& ranks);