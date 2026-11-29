#pragma once

#include <cstddef>
#include <vector>
#include <optional>
#include <deque>
#include <string>
#include "op_type.h"

// ----------------- 算子 ------------------
class OpRecord { // 表示为某个rank的一次具体提交，保存一次算子请求的信息
public:
    OpRecord(const std::string& name) :name(name){}
    std::string name;
    std::size_t nextElement = 0;
    OpType type = OpType::ALLREDUCE;     // 具体算子种类
    std::optional<AllReduceParams> allReduceParams;  // 这一次 AllReduce 的具体参数
    AllReducePhase phase = AllReducePhase::REDUCE_SCATTER;
    std::vector<int> reducedPart; // 已相加后的数据存放
    std::size_t retainCount = 0; // 保留计数器

    OpRecord() = default;
};


// ----------------- 通信域 ------------------
struct CommConfig{
    std::string group; // 通讯域的名称
    int myRank; // 该对象（卡）在这个通信域的组内编号
    int rankSize; 
    std::size_t queueCapacity = 0;
    bool asyncSubmitEnabled = false; // 检查该通信域是否开启异步模式
}; 

struct CollComm{ // 一个rank在本地持有的通信域对象,用于记录自己的算子队列和执行进度
    CommConfig config{};
    std::vector<OpRecord> opQueue; // 每个rank都有自己的队列，并且用下面两个做标记
    std::deque<MicroTask> taskStream; // 模拟底层硬件执行流（SQ / CUDA Stream）

    std::size_t head = 0; // 已经确定执行完成的位置
    std::size_t expand = 0; // 展开的位置
    std::size_t reclaimHead = 0;
    std::size_t tail = 0;

    bool ready = false; // 判断是否已经初始化

    bool stopLaunch = false; // 开关为true时，禁止展开新任务
    std::size_t retryCount = 0; // 统计触发了几次故障重放

    bool GetAsyncConfig(bool& enabled, std::size_t& capacity) const;
};

bool InitComm(const CommConfig& config, CollComm& comm);