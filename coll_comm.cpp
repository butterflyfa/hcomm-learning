#include "coll_comm.h"
#ifdef HCOMM_USE_CUDA
#include "cuda/cuda_backend.h"
#endif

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
bool ExecuteReduceScatterSumN(const std::vector<OpRecord*>& ops) {
    const std::size_t nRanks = ops.size();
    const std::size_t count = ops[0]->allReduceParams->count;
    const std::size_t base = count / nRanks;

    for (std::size_t r = 0; r < nRanks; ++r) {
        const std::size_t offset = r * base;
        const std::size_t len = (r + 1 == nRanks) ? (count - offset) : base;
        auto& part = ops[r]->reducedPart.emplace<std::vector<T>>(len, T{0});

        for (std::size_t src = 0; src < nRanks; ++src) {
            const T* srcIn = static_cast<const T*>(ops[src]->allReduceParams->input);
            for (std::size_t i = 0; i < len; ++i) {
                part[i] += srcIn[offset + i];
            }
        }
    }
    return true;
}

bool RunReduceScatterPhaseN(const std::vector<OpRecord*>& ops) {
    if (ops.size() < 2 || !ops[0]->allReduceParams) {
        return false;
    }

    const auto& p0 = *ops[0]->allReduceParams;

    for(const OpRecord* op : ops){
        if(!op || !op->allReduceParams || op->type != OpType::ALLREDUCE ||
        op->phase != AllReducePhase::REDUCE_SCATTER){
            return false;
        }
        const auto& p = *op->allReduceParams;
        if (p.count != p0.count || p.dataType != p0.dataType || p.reduceOp != ReduceOp::SUM){
            return false;
        }
        if (p.count > 0 && (!p.input || !p.output)) {
            return false;
        }
    }

    bool ok = false;
    if (p0.dataType == DataType::FP32) {
        ok = ExecuteReduceScatterSumN<float>(ops);
    } else if (p0.dataType == DataType::INT32) {
        ok = ExecuteReduceScatterSumN<int>(ops);
    }

    if (!ok) {
        return false;
    }
    for (OpRecord* op : ops) {
        op->phase = AllReducePhase::ALL_GATHER;
    }
    return true;
}

template <typename T>
bool ExecuteAllGatherN(const std::vector<OpRecord*>& ops) {
    const std::size_t nRanks = ops.size();
    const std::size_t count = ops[0]->allReduceParams->count;
    const std::size_t base = count / nRanks;

    // 检查每张卡上的数据个数和类型
    for (std::size_t src = 0; src < nRanks; ++src) {
        const std::size_t offset = src * base;
        const std::size_t len = (src + 1 == nRanks) ? (count - offset) : base;
        const auto* part = std::get_if<std::vector<T>>(&ops[src]->reducedPart);
        if (!part || part->size() != len) {
            return false;
        }
    }

    for(std::size_t src = 0;src < nRanks;++src){
        const std::size_t offset = src * base;
        const std::size_t len = (src + 1 == nRanks) ? (count - offset) : base;
        const auto& part = std::get<std::vector<T>>(ops[src]->reducedPart);

        for(std::size_t dst = 0;dst < nRanks; ++dst){
            T* dstOut = static_cast<T*>(ops[dst]->allReduceParams->output);
            for (std::size_t i =0;i<len;i++){
                dstOut[offset+i] = part[i];
            }
        }
    }
    return true;
}

bool RunAllGatherPhaseN(const std::vector<OpRecord*>& ops) {
    if (ops.size() < 2 || !ops[0]->allReduceParams) {
        return false;
    }

    const auto& p0 = *ops[0]->allReduceParams;

    for (const OpRecord* op : ops) {
        if (!op || !op->allReduceParams || op->type != OpType::ALLREDUCE ||
            op->phase != AllReducePhase::ALL_GATHER) {
            return false;
        }
        const auto& p = *op->allReduceParams;
        if (p.count != p0.count || p.dataType != p0.dataType ||
            (p.count > 0 && !p.output)) {
            return false;
        }
    }

    if (p0.dataType == DataType::FP32) {
        return ExecuteAllGatherN<float>(ops);
    }
    if (p0.dataType == DataType::INT32) {
        return ExecuteAllGatherN<int>(ops);
    }
    return false;
}

constexpr std::size_t ONESHOT_MAX_BYTES = 16 * 1024; // 对标 HCCL 的 16KB 小包阈值

std::size_t ElementSize(DataType dt) {
    return (dt == DataType::FP32 || dt == DataType::INT32) ? 4 : 0;
}
// 选择器
AllReduceAlgo SelectAllReduceAlgo(const AllReduceParams& params) {
    if (params.algo != AllReduceAlgo::AUTO) {
        return params.algo;
    }
    const std::size_t dataBytes = params.count * ElementSize(params.dataType);
    return (dataBytes <= ONESHOT_MAX_BYTES) ? AllReduceAlgo::ONESHOT : AllReduceAlgo::RING;
}

template <typename T>
bool ExecuteDirectAllReduceN(const std::vector<OpRecord*>& ops) {
    const std::size_t nRanks = ops.size();
    const std::size_t count = ops[0]->allReduceParams->count;

    
    for (std::size_t i = 0; i < count; ++i) {
        T sum = T{0};
        for (std::size_t src = 0; src < nRanks; ++src) {
            const T* srcIn = static_cast<const T*>(ops[src]->allReduceParams->input);
            sum += srcIn[i];
        }
        for (std::size_t dst = 0; dst < nRanks; ++dst) {
            T* dstOut = static_cast<T*>(ops[dst]->allReduceParams->output);
            dstOut[i] = sum;
        }
    }
    return true;
}

bool RunDirectAllReduceN(const std::vector<OpRecord*>& ops) {
    if (ops.size() < 2 || !ops[0]->allReduceParams) {
        return false;
    }
    const auto& p0 = *ops[0]->allReduceParams;
    for (const OpRecord* op : ops) {
        if (!op || !op->allReduceParams || op->type != OpType::ALLREDUCE) {
            return false;
        }
        const auto& p = *op->allReduceParams;
        if (p.count != p0.count || p.dataType != p0.dataType || p.reduceOp != ReduceOp::SUM) {
            return false;
        }
        if (p.count > 0 && (!p.input || !p.output)) {
            return false;
        }
    }
    if (p0.dataType == DataType::FP32) {
        return ExecuteDirectAllReduceN<float>(ops);
    }
    if (p0.dataType == DataType::INT32) {
        return ExecuteDirectAllReduceN<int>(ops);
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
    if (params.reduceOp != ReduceOp::SUM) {
        return false;
    }
    if (params.count > 0 && (!params.input || !params.output)) {
        return false;
    }

    op.phase = AllReducePhase::REDUCE_SCATTER;
    if (comm.config.backend == BackendType::CUDA) {
        comm.taskStream.push_back(MicroTask{comm.expand, MicroTaskType::DIRECT_ALLREDUCE});
        comm.taskStream.push_back(MicroTask{comm.expand, MicroTaskType::COMPLETE_MARKER});
    } else {
        const AllReduceAlgo al = SelectAllReduceAlgo(params);
        if (al == AllReduceAlgo::ONESHOT) {
            comm.taskStream.push_back(MicroTask{comm.expand, MicroTaskType::DIRECT_ALLREDUCE});
            comm.taskStream.push_back(MicroTask{comm.expand, MicroTaskType::COMPLETE_MARKER});
        } else if (al == AllReduceAlgo::RING) {
            comm.taskStream.push_back(MicroTask{comm.expand, MicroTaskType::REDUCE_SCATTER});
            comm.taskStream.push_back(MicroTask{comm.expand, MicroTaskType::ALL_GATHER});
            comm.taskStream.push_back(MicroTask{comm.expand, MicroTaskType::COMPLETE_MARKER});
        } else {
            return false;
        }
    }

    ++comm.expand;
    return true;
}

ProgressResult StepTaskStream(const std::vector<CollComm*>& ranks, bool& failOnAllGather) {
    const std::size_t nRanks = ranks.size();
    if(nRanks < 2 || !ranks[0] || !ranks[0]->ready || ranks[0]->opQueue.empty()){
        return ProgressResult::ERROR;
    }

    // 核对所有卡是否都存在一个通信域中
    const std::string& group = ranks[0]->config.group;
    const BackendType backend = ranks[0]->config.backend;
    for (std::size_t r = 0 ;r < nRanks; r++){
        const CollComm* c = ranks[r];
        if (!c || !c->ready || c->opQueue.empty() ||
            c->config.group != group ||
            c->config.backend != backend ||
            c->config.rankSize != static_cast<int>(nRanks) ||
            c->config.myRank != static_cast<int>(r)) {
            return ProgressResult::ERROR;
        }
    }
    // 如果还有卡内是空的 就等一等
    for (const CollComm* c : ranks) {
        if (c->taskStream.empty()) {
            return ProgressResult::WAITING;
        }
    }

    const MicroTask t0 = ranks[0]->taskStream.front();
    for (const CollComm* c : ranks) {
        const MicroTask tr = c->taskStream.front();
        if (tr.opSeq != t0.opSeq || tr.type != t0.type || c->head != t0.opSeq) {
            return ProgressResult::ERROR;
        }
    }

    std::vector<OpRecord*> ops(nRanks, nullptr);
    for (std::size_t r = 0; r < nRanks; ++r) {
    ops[r] = &ranks[r]->opQueue[t0.opSeq % ranks[r]->opQueue.size()];
    }
    
    if (t0.type == MicroTaskType::DIRECT_ALLREDUCE) {
        if (failOnAllGather) {
            failOnAllGather = false;
            return ProgressResult::RETRYABLE_ERROR;
        }
        if (backend == BackendType::CUDA) {
#ifdef HCOMM_USE_CUDA
            if (nRanks != 2 || !ops[0]->allReduceParams || !ops[1]->allReduceParams) {
                return ProgressResult::ERROR;
            }
            const auto& p0 = *ops[0]->allReduceParams;
            const auto& p1 = *ops[1]->allReduceParams;
            if (p0.count != p1.count || p0.dataType != DataType::FP32 || p1.dataType != DataType::FP32 ||
                p0.reduceOp != ReduceOp::SUM || p1.reduceOp != ReduceOp::SUM) {
                return ProgressResult::ERROR;
            }
            if (!RunCudaDualAllReduce(static_cast<const float*>(p0.input),
                                      static_cast<const float*>(p1.input),
                                      static_cast<float*>(p0.output),
                                      static_cast<float*>(p1.output),
                                      p0.count)) {
                return ProgressResult::ERROR;
            }
#else
            return ProgressResult::ERROR;
#endif
        } else {
            if (!RunDirectAllReduceN(ops)) {
                return ProgressResult::ERROR;
            }
        }
        for (CollComm* c : ranks) {
            c->taskStream.pop_front();
        }
        return ProgressResult::IN_PROGRESS;
    }

    if (t0.type == MicroTaskType::REDUCE_SCATTER) {
        if (!RunReduceScatterPhaseN(ops)) {
            return ProgressResult::ERROR;
        }
        for (CollComm* c : ranks) {
            c->taskStream.pop_front();
        }
        return ProgressResult::IN_PROGRESS;
    }

    if (t0.type == MicroTaskType::ALL_GATHER) {
        if (failOnAllGather) {
            failOnAllGather = false;
            return ProgressResult::RETRYABLE_ERROR;
        }
        if (!RunAllGatherPhaseN(ops)) {
            return ProgressResult::ERROR;
        }
        for (CollComm* c : ranks) {
            c->taskStream.pop_front();
        }
        return ProgressResult::IN_PROGRESS;
    }

    if (t0.type == MicroTaskType::COMPLETE_MARKER) {
        bool allOk = true;
        for (CollComm* c : ranks) {
            c->taskStream.pop_front();
            allOk = TryConfirmNext(*c) && allOk;
        }
        return allOk ? ProgressResult::COMPLETED : ProgressResult::ERROR;
    }

    return ProgressResult::ERROR;
}

bool RecoverFromFault(const std::vector<CollComm*>& ranks) {
    if (ranks.size() < 2 || !ranks[0] || !ranks[0]->ready) {
        return false;
    }

    const std::size_t baseHead = ranks[0]->head;
    for (const CollComm* c : ranks) {
        if (!c || !c->ready || c->head != baseHead) {
            return false;
        }
    }
    for (CollComm* c : ranks) {
        c->stopLaunch = true;
        c->taskStream.clear();
        c->expand = c->head;
        ++c->retryCount;
        c->stopLaunch = false;
    }
    return true;
}

ProgressResult StepTaskStream(CollComm& rank0, CollComm& rank1, bool& failOnAllGather) {
    return StepTaskStream(std::vector<CollComm*>{&rank0, &rank1}, failOnAllGather);
}
bool RecoverFromFault(CollComm& rank0, CollComm& rank1) {
    return RecoverFromFault(std::vector<CollComm*>{&rank0, &rank1});
}