#include <cstddef>
#include <iostream>
#include <string>
#include <vector>
#include "coll_comm.h"
#include "op_type.h"

bool TryEnqueue(CollComm& comm, const OpRecord& op) {
    if (!comm.ready || comm.opQueue.size() == 0 || comm.reclaimHead > comm.tail) {
        return false;
    }

    // 还未被回收的算子数：tail - reclaimHead
    if (comm.tail - comm.reclaimHead >= comm.opQueue.size()) {
        return false;
    }

    const std::size_t slot = comm.tail % comm.opQueue.size();
    comm.opQueue[slot] = op;
    ++comm.tail;
    return true;
}

bool Submit(CollComm& comm, const OpRecord& op) {
    if(comm.ready == false)
        return false;

    return TryEnqueue(comm, op);    
}

bool SubmitAllReduce(CollComm& comm, const AllReduceParams& params){
    OpRecord op("AllReduce"); // 定义一个算子，名字叫Allreduce
    op.type = OpType::ALLREDUCE;
    op.allReduceParams = params;
    return Submit(comm, op);
}


bool TryUnfoldNext(CollComm& comm) {
    constexpr std::size_t NORMAL_UNFOLD_WINDOW = 2;

    if(!comm.ready || comm.opQueue.empty() || comm.expand >= comm.tail || comm.stopLaunch){
        return false;
    }
    if(comm.expand >= comm.tail || comm.expand - comm.head >= NORMAL_UNFOLD_WINDOW){
        return false;
    }

    auto& op = comm.opQueue[comm.expand % comm.opQueue.size()];
    if(op.type != OpType::ALLREDUCE || !op.allReduceParams){
        return false;
    }

    const auto& params = *op.allReduceParams;

    if(params.reduceOp != ReduceOp::SUM || params.count % 2 != 0){
        return false;
    }
    if(params.count > 0 && (!params.input || !params.output)) {
        return false;
    }
    op.phase = AllReducePhase::REDUCE_SCATTER;

    comm.taskStream.push_back(MicroTask{comm.expand, MicroTaskType::REDUCE_SCATTER});
    comm.taskStream.push_back(MicroTask{comm.expand, MicroTaskType::ALL_GATHER});
    comm.taskStream.push_back(MicroTask{comm.expand, MicroTaskType::COMPLETE_MARKER});

    ++comm.expand;
    return true;
}

void TryReclaim(CollComm& comm){
    while(comm.reclaimHead < comm.head){
        auto& slot = comm.opQueue[comm.reclaimHead % comm.opQueue.size()];
        if(slot.retainCount > 0){
            break;
        }
        slot = OpRecord{}; // 擦除残留脏对象
        ++comm.reclaimHead;
    }
}

bool TryConfirmNext(CollComm& comm){ // 收到完成通知后，回收已展开的算子记录
    if(!comm.ready || comm.head == comm.expand) 
        return false;
    else{
        comm.head++;
        TryReclaim(comm);
        return true;
    }
}



ProgressResult ExecuteAllReduceSum(const AllReduceParams& rank0, const AllReduceParams& rank1, std::size_t& next0 , std::size_t& next1, FaultPoint& faultPoint){
    if (next0 != next1 || next0 > rank0.count) {
    return ProgressResult::ERROR;
}
    
    if (rank0.count != rank1.count ||
    rank0.reduceOp != ReduceOp::SUM ||
    rank1.reduceOp != ReduceOp::SUM) {
    return ProgressResult::ERROR;
}

    if (rank0.count > 0 &&
    (!rank0.input || !rank1.input || !rank0.output || !rank1.output)) {
    return ProgressResult::ERROR;
}

    if(faultPoint == FaultPoint::BEFORE_EXECUTE){
        faultPoint = FaultPoint::NONE;
        return ProgressResult::RETRYABLE_ERROR;
    }
    // 如果说是在执行之前就报错，那就返回一个重执行的信号

    //TODO: cuda做并行运算，用gpu并行计算各元素的和
    for(std::size_t i = next0; i<rank0.count;i++){ // 打上检查点，如果重执行了，就会记得已经完成过哪些计算了
        int sum = rank0.input[i] + rank1.input[i];
        rank0.output[i] = sum;
        rank1.output[i] = sum;

        next0 = i + 1;
        next1 = i + 1;

        if(faultPoint == FaultPoint::AFTER_FIRST_ELEMENT && i == 0 && next0 < rank0.count){ // 如果报错发生在第一个元素计算之后，并且后续还存在有需要计算的元素
            faultPoint = FaultPoint::NONE;
            return ProgressResult::RETRYABLE_ERROR;
        }
    }
    return ProgressResult::COMPLETED;
}

ProgressResult TryRunNextAllReduce(CollComm& rank0, CollComm& rank1, FaultPoint& failOnce){ // 调度层面的AllReduce

    if (!rank0.ready || !rank1.ready || // 是否已经初始化
    rank0.config.group != rank1.config.group || // 是否属于同一个通信域
    rank0.config.rankSize != 2 || rank1.config.rankSize != 2 || // 是否只允许两个设备进行通信)
    rank0.config.myRank != 0 || rank1.config.myRank != 1) // 是否传的是同一张卡
    {
    return ProgressResult::ERROR;
    }

            
    if (rank0.head == rank0.tail || rank1.head == rank1.tail) {
    return ProgressResult::WAITING;
    }
    
    // 两边都提交了记录，并且当前处理的是同一轮
    if(rank0.head != rank1.head) {
        return ProgressResult::ERROR;
    }

    auto& op0 = rank0.opQueue[rank0.head % rank0.opQueue.size()];
    auto& op1 = rank1.opQueue[rank1.head % rank1.opQueue.size()];

    if (!op0.allReduceParams || !op1.allReduceParams ||
    op0.type != OpType::ALLREDUCE ||
    op1.type != OpType::ALLREDUCE) {
        return ProgressResult::ERROR;
    }

    if (rank0.expand == rank0.head && !TryUnfoldNext(rank0)) { // 判断已展开的会不会和已完成的同一处，意思就是判断是不是都执行完了
        return ProgressResult::ERROR;                                           //并且就直接在判断中执行展开函数
    }
    if (rank1.head == rank1.expand && !TryUnfoldNext(rank1)) {
        return ProgressResult::ERROR;
    }

    const auto result = ExecuteAllReduceSum(
        *op0.allReduceParams, *op1.allReduceParams,
        op0.nextElement, op1.nextElement, failOnce);

    if (result != ProgressResult::COMPLETED) {
        return result;
    }

        // 求和成功后，回收两条记录
    const bool confirmed0 = TryConfirmNext(rank0);
    const bool confirmed1 = TryConfirmNext(rank1);

    if(confirmed0 && confirmed1){
        return ProgressResult::COMPLETED;
    }

    return ProgressResult::ERROR;
}

ProgressResult RunAllReduceWithOneRetry(CollComm& rank0,CollComm& rank1, FaultPoint& faultpoint){ // 测试一次重传
    ProgressResult result = TryRunNextAllReduce(rank0, rank1, faultpoint);
    if(result == ProgressResult::RETRYABLE_ERROR){
        result = TryRunNextAllReduce(rank0, rank1, faultpoint);
        return result;
    }
    else{
        return result;
    }
}


// 分步计算 Allreduce = ReduceScatter + Allgather
bool ExecuteReduceScatterSum(const AllReduceParams& rank0, const AllReduceParams& rank1){
    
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

    std::size_t half = rank0.count / 2;
    for(std::size_t i = 0;i < half;i++){
        int pre_sum = rank0.input[i] + rank1.input[i];
        rank0.output[i] = pre_sum; // 前半部分给rank0

        int last_sum = rank0.input[half +i] + rank1.input[half+i];
        rank1.output[i] = last_sum; // 后半部分给rank1
    }
    return true;

}

bool RunReduceScatterPhase(OpRecord& op0, OpRecord& op1){
    if (!op0.allReduceParams || !op1.allReduceParams ||
    op0.type != OpType::ALLREDUCE || op1.type != OpType::ALLREDUCE ||
    op0.phase != AllReducePhase::REDUCE_SCATTER ||
    op1.phase != AllReducePhase::REDUCE_SCATTER) {
    return false;
}

    auto scatter0 = *op0.allReduceParams;
    auto scatter1 = *op1.allReduceParams;
    if (scatter0.count != scatter1.count || scatter0.count % 2 != 0) {
        return false;
}
    const std::size_t half = scatter0.count / 2;
    op0.reducedPart.resize(half);
    op1.reducedPart.resize(half);

    scatter0.output = op0.reducedPart.data();
    scatter1.output = op1.reducedPart.data();
    // 指定输出结果要写到哪去

    if(!ExecuteReduceScatterSum(scatter0, scatter1)){
        return false;
    }

    op0.phase = AllReducePhase::ALL_GATHER;
    op1.phase = AllReducePhase::ALL_GATHER;
    return true;
}


// 得先传一组输入数组进来，然后再用output去接收AllGather过后的数组
bool ExecuteAllGather(const int* part0, const int* part1,std::size_t partCount, int* output0, int* output1){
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


bool RunAllGatherPhase(const OpRecord& op0, const OpRecord& op1){
        if (!op0.allReduceParams || !op1.allReduceParams ||
        op0.type != OpType::ALLREDUCE ||
        op1.type != OpType::ALLREDUCE ||
        op0.phase != AllReducePhase::ALL_GATHER ||
        op1.phase != AllReducePhase::ALL_GATHER) {
        return false;
    }
    
    const auto& params0 = *op0.allReduceParams;
    const auto& params1 = *op1.allReduceParams;

    if (params0.count != params1.count || params0.count % 2 != 0) {
    return false;
    }

    const std::size_t half = params0.count / 2;
    if (op0.reducedPart.size() != half ||
    op1.reducedPart.size() != half) {
    return false;
    }

        return ExecuteAllGather(op0.reducedPart.data(),op1.reducedPart.data(),
        half,
        params0.output,
        params1.output);
}

ProgressResult TryRunNextTwoPhaseAllReduce(CollComm& rank0, CollComm& rank1){
    // 1. 检查两个通信域本身是否合法
    if (!rank0.ready || !rank1.ready ||
        rank0.config.group != rank1.config.group ||
        rank0.config.rankSize != 2 || rank1.config.rankSize != 2 ||
        rank0.config.myRank != 0 || rank1.config.myRank != 1) {
        return ProgressResult::ERROR;
    }
    // 2. 先判空！有一边还没提交算子就等一等
    if (rank0.head == rank0.tail || rank1.head == rank1.tail) {
        return ProgressResult::WAITING;
    }
    // 3. 检查两边是不是在跑同一轮算子
    if (rank0.head != rank1.head) {
        return ProgressResult::ERROR;
    }
    
    auto& op0 = rank0.opQueue[rank0.head % rank0.opQueue.size()];
    auto& op1 = rank1.opQueue[rank1.head % rank1.opQueue.size()];

    if (!op0.allReduceParams || !op1.allReduceParams ||
    op0.type != OpType::ALLREDUCE || op1.type != OpType::ALLREDUCE) {
    return ProgressResult::ERROR;
}
    if (op0.allReduceParams->count > 0 &&
    (!op0.allReduceParams->input || !op0.allReduceParams->output ||
     !op1.allReduceParams->input || !op1.allReduceParams->output)) {
    return ProgressResult::ERROR;
}

    if (rank0.expand == rank0.head && !TryUnfoldNext(rank0)) {
        return ProgressResult::ERROR;
    }
    if (rank1.expand == rank1.head && !TryUnfoldNext(rank1)) {
        return ProgressResult::ERROR;
    }
    // 如果还没展开 那就再试试看能不能展开
    if (rank0.expand != rank1.expand) {
        return ProgressResult::ERROR;
    }

    if (op0.phase == AllReducePhase::REDUCE_SCATTER && op1.phase == AllReducePhase::REDUCE_SCATTER){
        if (!RunReduceScatterPhase(op0, op1)) {
            return ProgressResult::ERROR;
        }
        return ProgressResult::IN_PROGRESS;
    }

    if (op0.phase == AllReducePhase::ALL_GATHER && op1.phase == AllReducePhase::ALL_GATHER) {
        if (!RunAllGatherPhase(op0, op1)) {
            return ProgressResult::ERROR;
        }
        const bool ok0 = TryConfirmNext(rank0);
        const bool ok1 = TryConfirmNext(rank1);
        return (ok0 && ok1) ? ProgressResult::COMPLETED : ProgressResult::ERROR;
    }
    return ProgressResult::ERROR;

}


bool ExecuteTwoPhaseAllReduce(const AllReduceParams& rank0,const AllReduceParams& rank1){
    if (rank0.count != rank1.count ||
    rank0.reduceOp != ReduceOp::SUM ||
    rank1.reduceOp != ReduceOp::SUM ||
    rank0.count % 2 != 0) {
    return false;
    }

    std::size_t half = rank0.count / 2;
    std::vector<int> part0(half);
    std::vector<int> part1(half);


    auto scatter0 = rank0;
    auto scatter1 = rank1;
    scatter0.output = part0.data(); // data()函数的意思是指向part0存放元素的位置
    scatter1.output = part1.data();
    // 先把rank0的输出暂存到一个数组上，目的是为了让后面那个AllGather能够有合适的输入数组

    if(!ExecuteReduceScatterSum(scatter0, scatter1)){
        return false;
    }

    return ExecuteAllGather(part0.data(),part1.data(),half, rank0.output,rank1.output);
}

ProgressResult StepTaskStream(CollComm& rank0, CollComm& rank1, bool& failOnAllGather){

    if (!rank0.ready || !rank1.ready ||
        rank0.opQueue.empty() || rank1.opQueue.empty() ||
        rank0.config.group != rank1.config.group) {
        return ProgressResult::ERROR;
    }

    if(rank0.taskStream.empty() || rank1.taskStream.empty()){
        return ProgressResult::WAITING;
    }
    const MicroTask t0 = rank0.taskStream.front();
    const MicroTask t1 = rank1.taskStream.front();
    
    if(t0.opSeq != t1.opSeq || t0.type != t1.type ||
    t0.opSeq != rank0.head || t1.opSeq != rank1.head){
        return ProgressResult::ERROR;
    }

    auto& op0 = rank0.opQueue[t0.opSeq % rank0.opQueue.size()];
    auto& op1 = rank1.opQueue[t1.opSeq % rank1.opQueue.size()];

    if(t0.type == MicroTaskType::REDUCE_SCATTER){
        if(!RunReduceScatterPhase(op0, op1)){
            return ProgressResult::ERROR;
        }
        rank0.taskStream.pop_front();
        rank1.taskStream.pop_front();

        return ProgressResult::IN_PROGRESS;
    }

    if (t0.type == MicroTaskType::ALL_GATHER) {

        if (failOnAllGather) {
        failOnAllGather = false; // 只模拟断网一次，下次重跑时网就恢复了
        return ProgressResult::RETRYABLE_ERROR; // 注意：此时上一步 Scatter 已经被 pop_front 删没了，流已经残缺了！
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
        // 跑到打卡指令，整个大算子才算彻底完工，推进 head 并回收槽位！
        const bool ok0 = TryConfirmNext(rank0);
        const bool ok1 = TryConfirmNext(rank1);
        return (ok0 && ok1) ? ProgressResult::COMPLETED : ProgressResult::ERROR;
    }
    return ProgressResult::ERROR;
}

    bool RecoverFromFault(CollComm& rank0, CollComm& rank1){
        if (!rank0.ready || !rank1.ready || rank0.head != rank1.head) {
        return false; // 两边已完成的算子边界必须一致才能对齐重放
        }

        // 1. 停流冻结 (STOP_LAUNCH)
        rank0.stopLaunch = true;
        rank1.stopLaunch = true;
        // 2. 清空两边残缺的硬件流微任务 (RESET)
        rank0.taskStream.clear();
        rank1.taskStream.clear();
        // 3. 只把展开边界 expand 退回到已完成边界 head，保留已完成的成果 (REPLAY)
        rank0.expand = rank0.head;
        rank1.expand = rank1.head;
        ++rank0.retryCount;
        ++rank1.retryCount;
        // 4. 解除停流封锁，后面调 TryUnfoldNext 就会自动从 head 处重新展开重跑！
        rank0.stopLaunch = false;
        rank1.stopLaunch = false;
        return true;
    }

    bool RunCommEngine(CollComm& rank0, CollComm& rank1, bool& failOnce, std::size_t maxRetries = 3){
        while (TryUnfoldNext(rank0) && TryUnfoldNext(rank1)) {}

        while(rank0.head < rank0.tail || rank1.head < rank1.tail){
            ProgressResult res = StepTaskStream(rank0, rank1, failOnce);

            if (res == ProgressResult::RETRYABLE_ERROR) {
            // 超过最大重试上限（比如网线彻底断了），放弃治疗向上报错！
            if (rank0.retryCount >= maxRetries) {
                return false;
            }
            if (!RecoverFromFault(rank0, rank1)) {
                return false;
            }
            while (TryUnfoldNext(rank0) && TryUnfoldNext(rank1)) {}
            continue;
        }
            if (res == ProgressResult::ERROR || res == ProgressResult::WAITING) {
            return false;
        }
        // 正常跑完一步，若窗口腾出位置就自动补展开下一单
            while (TryUnfoldNext(rank0) && TryUnfoldNext(rank1)) {}

        }
        return true;
    }

int main() {
    
    return 0;
}