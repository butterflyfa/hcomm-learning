#include "coll_comm.h"

namespace {

constexpr std::size_t NORMAL_UNFOLD_WINDOW = 2;

bool TryEnqueue(CollComm& comm, const OpRecord& op) {
    if (!comm.ready || comm.opQueue.empty() || comm.reclaimHead > comm.tail) {
        return false;
    }
    if (comm.tail - comm.reclaimHead >= comm.opQueue.size()) {
        return false;
    }

    const std::size_t slot = comm.tail % comm.opQueue.size();
    comm.opQueue[slot] = op;
    ++comm.tail;
    return true;
}

bool Submit(CollComm& comm, const OpRecord& op) {
    if (!comm.ready) {
        return false;
    }
    return TryEnqueue(comm, op);
}

void TryReclaim(CollComm& comm) {
    while (comm.reclaimHead < comm.head) {
        auto& slot = comm.opQueue[comm.reclaimHead % comm.opQueue.size()];
        if (slot.retainCount > 0) {
            break;
        }
        slot = OpRecord{};
        ++comm.reclaimHead;
    }
}

bool TryConfirmNext(CollComm& comm) {
    if (!comm.ready || comm.head == comm.expand) {
        return false;
    }
    ++comm.head;
    TryReclaim(comm);
    return true;
}

template <typename T>
bool ExecuteReduceScatterSum(const AllReduceParams& rank0, const AllReduceParams& rank1) {
    if (rank0.count != rank1.count ||
        rank0.reduceOp != ReduceOp::SUM ||
        rank1.reduceOp != ReduceOp::SUM ||
        rank0.count % 2 != 0) {
        return false;
    }
    if (rank0.count > 0 &&
        (!rank0.input || !rank1.input || !rank0.output || !rank1.output)) {
        return false;
    }

    const T* in0 = static_cast<const T*>(rank0.input);
    const T* in1 = static_cast<const T*>(rank1.input);
    T* out0 = static_cast<T*>(rank0.output);
    T* out1 = static_cast<T*>(rank1.output);

    const std::size_t half = rank0.count / 2;
    for (std::size_t i = 0; i < half; ++i) {
        out0[i] = in0[i] + in1[i];
        out1[i] = in0[i + half] + in1[i + half];
      }
    return true;
}

bool RunReduceScatterPhase(OpRecord& op0, OpRecord& op1) {
    if (!op0.allReduceParams || !op1.allReduceParams ||
        op0.type != OpType::ALLREDUCE || op1.type != OpType::ALLREDUCE ||
        op0.phase != AllReducePhase::REDUCE_SCATTER ||
        op1.phase != AllReducePhase::REDUCE_SCATTER) {
        return false;
    }

    auto scatter0 = *op0.allReduceParams;
    auto scatter1 = *op1.allReduceParams;

    if (scatter0.count != scatter1.count ||
    scatter0.dataType != scatter1.dataType ||
    scatter0.count % 2 != 0) {
        return false;
}

    const std::size_t half = scatter0.count / 2;

    if (scatter0.dataType == DataType::FP32) {
        auto& part0 = op0.reducedPart.emplace<std::vector<float>>(half);
        auto& part1 = op1.reducedPart.emplace<std::vector<float>>(half);

        scatter0.output = part0.data();
        scatter1.output = part1.data();

        if (!ExecuteReduceScatterSum<float>(scatter0, scatter1)) {
            return false;
    }
}
    else if(scatter0.dataType == DataType::INT32){
        auto& part0 = op0.reducedPart.emplace<std::vector<int>>(half);
        auto& part1 = op1.reducedPart.emplace<std::vector<int>>(half);

        scatter0.output = part0.data();
        scatter1.output = part1.data();
    
        if (!ExecuteReduceScatterSum<int>(scatter0, scatter1)) {
            return false;
    }
}
    else{
        return false;
    }

    op0.phase = AllReducePhase::ALL_GATHER;
    op1.phase = AllReducePhase::ALL_GATHER;
    return true;
}

template <typename T>
bool ExecuteAllGather(const T* part0, const T* part1, std::size_t partCount, T* output0, T* output1) {
    if (partCount > 0 && (!part0 || !part1 || !output0 || !output1)) {
        return false;
    }

    for (std::size_t i = 0; i < partCount; ++i) {
        output0[i] = part0[i];
        output1[i] = part0[i];
        output0[partCount + i] = part1[i];
        output1[partCount + i] = part1[i];
    }
    return true;
}

bool RunAllGatherPhase(const OpRecord& op0, const OpRecord& op1) {
    if (!op0.allReduceParams || !op1.allReduceParams ||
        op0.type != OpType::ALLREDUCE || op1.type != OpType::ALLREDUCE ||
        op0.phase != AllReducePhase::ALL_GATHER ||
        op1.phase != AllReducePhase::ALL_GATHER) {
        return false;
    }

    const auto& params0 = *op0.allReduceParams;
    const auto& params1 = *op1.allReduceParams;
    if (params0.count != params1.count || params0.count % 2 != 0 ||
    params0.dataType != params1.dataType) {
        return false;
    }

    const std::size_t half = params0.count / 2;

    if(params0.dataType == DataType::FP32){
        const auto* part0 = std::get_if<std::vector<float>>(&op0.reducedPart);
        const auto* part1 = std::get_if<std::vector<float>>(&op1.reducedPart);

        if (!part0 || !part1 || part0->size() != half || part1->size() != half) {
            return false;
        }

        return ExecuteAllGather(part0->data(), part1->data(), half, static_cast<float*>(params0.output), static_cast<float*>(params1.output));
    }

    if(params0.dataType == DataType::INT32){
        const auto* part0 = std::get_if<std::vector<int>>(&op0.reducedPart);
        const auto* part1 = std::get_if<std::vector<int>>(&op1.reducedPart);

        if (!part0 || !part1 || part0->size() != half || part1->size() != half) {
            return false;
        }

        return ExecuteAllGather(part0->data(), part1->data(), half, static_cast<int*>(params0.output), static_cast<int*>(params1.output));
    }
    return false;
}

} // namespace

bool InitComm(const CommConfig& config, CollComm& comm) {
    if (comm.ready) {
        return false;
    }
    if (config.group.empty() || config.rankSize <= 0 ||
        config.myRank < 0 || config.myRank >= config.rankSize ||
        config.queueCapacity == 0) {
        return false;
    }

    comm.config = config;
    comm.opQueue.clear();
    comm.opQueue.resize(config.queueCapacity);
    comm.taskStream.clear();

    comm.reclaimHead = 0;
    comm.head = 0;
    comm.expand = 0;
    comm.tail = 0;
    comm.stopLaunch = false;
    comm.retryCount = 0;
    comm.ready = true;
    return true;
}

bool CollComm::GetAsyncConfig(bool& enabled, std::size_t& capacity) const {
    enabled = config.asyncSubmitEnabled;
    capacity = config.queueCapacity;
    return true;
}

bool SubmitAllReduce(CollComm& comm, const AllReduceParams& params) {
    OpRecord op("AllReduce");
    op.type = OpType::ALLREDUCE;
    op.allReduceParams = params;
    return Submit(comm, op);
}

bool TryUnfoldNext(CollComm& comm) {
    if (!comm.ready || comm.opQueue.empty() || comm.stopLaunch || comm.head > comm.expand) {
        return false;
    }
    if (comm.expand >= comm.tail || comm.expand - comm.head >= NORMAL_UNFOLD_WINDOW) {
        return false;
    }

    auto& op = comm.opQueue[comm.expand % comm.opQueue.size()];
    if (op.type != OpType::ALLREDUCE || !op.allReduceParams) {
        return false;
    }

    const auto& params = *op.allReduceParams;
    if (params.reduceOp != ReduceOp::SUM || params.count % 2 != 0) {
        return false;
    }
    if (params.count > 0 && (!params.input || !params.output)) {
        return false;
    }

    op.phase = AllReducePhase::REDUCE_SCATTER;
    comm.taskStream.push_back(MicroTask{comm.expand, MicroTaskType::REDUCE_SCATTER});
    comm.taskStream.push_back(MicroTask{comm.expand, MicroTaskType::ALL_GATHER});
    comm.taskStream.push_back(MicroTask{comm.expand, MicroTaskType::COMPLETE_MARKER});

    ++comm.expand;
    return true;
}

ProgressResult StepTaskStream(CollComm& rank0, CollComm& rank1, bool& failOnAllGather) {
    if (!rank0.ready || !rank1.ready ||
        rank0.opQueue.empty() || rank1.opQueue.empty() ||
        rank0.config.group != rank1.config.group ||
        rank0.config.rankSize != 2 || rank1.config.rankSize != 2 ||
        rank0.config.myRank != 0 || rank1.config.myRank != 1) {
        return ProgressResult::ERROR;
    }

    if (rank0.taskStream.empty() || rank1.taskStream.empty()) {
        return ProgressResult::WAITING;
    }

    const MicroTask t0 = rank0.taskStream.front();
    const MicroTask t1 = rank1.taskStream.front();
    if (t0.opSeq != t1.opSeq || t0.type != t1.type ||
        t0.opSeq != rank0.head || t1.opSeq != rank1.head) {
        return ProgressResult::ERROR;
    }

    auto& op0 = rank0.opQueue[t0.opSeq % rank0.opQueue.size()];
    auto& op1 = rank1.opQueue[t1.opSeq % rank1.opQueue.size()];

    if (t0.type == MicroTaskType::REDUCE_SCATTER) {
        if (!RunReduceScatterPhase(op0, op1)) {
            return ProgressResult::ERROR;
        }
        rank0.taskStream.pop_front();
        rank1.taskStream.pop_front();
        return ProgressResult::IN_PROGRESS;
    }

    if (t0.type == MicroTaskType::ALL_GATHER) {
        if (failOnAllGather) {
            failOnAllGather = false;
            return ProgressResult::RETRYABLE_ERROR;
        }
        if (!RunAllGatherPhase(op0, op1)) {
            return ProgressResult::ERROR;
        }
        rank0.taskStream.pop_front();
        rank1.taskStream.pop_front();
        return ProgressResult::IN_PROGRESS;
    }

    if (t0.type == MicroTaskType::COMPLETE_MARKER) {
        rank0.taskStream.pop_front();
        rank1.taskStream.pop_front();
        const bool ok0 = TryConfirmNext(rank0);
        const bool ok1 = TryConfirmNext(rank1);
        return (ok0 && ok1) ? ProgressResult::COMPLETED : ProgressResult::ERROR;
    }

    return ProgressResult::ERROR;
}

bool RecoverFromFault(CollComm& rank0, CollComm& rank1) {
    if (!rank0.ready || !rank1.ready || rank0.head != rank1.head) {
        return false;
    }

    rank0.stopLaunch = true;
    rank1.stopLaunch = true;

    rank0.taskStream.clear();
    rank1.taskStream.clear();

    rank0.expand = rank0.head;
    rank1.expand = rank1.head;
    ++rank0.retryCount;
    ++rank1.retryCount;

    rank0.stopLaunch = false;
    rank1.stopLaunch = false;
    return true;
}
