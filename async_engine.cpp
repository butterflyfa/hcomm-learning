#include <exception>
#include "async_engine.h"

namespace {

bool UnfoldWindowPair(CollComm& rank0, CollComm& rank1) {
    while (true) {
        const bool u0 = TryUnfoldNext(rank0);
        const bool u1 = TryUnfoldNext(rank1);
        if (u0 != u1) {
            return false; // 两卡展开结果不一致属于状态异常
        }
        if (!u0) {
            return true;  // 正常达到窗口上限或无待展开算子
        }
    }
}

void WorkerLoop(AsyncEngine* eng){
    std::unique_lock<std::mutex> lock(eng->mtx); // 若主线程还拿着锁 则等待
    while(true){
        while (!eng->stopRequested && !eng->fatalError &&
               eng->rank0->head == eng->rank0->tail &&
               eng->rank1->head == eng->rank1->tail) {
            eng->cv.wait(lock);
    }

        if(eng->fatalError){
            break;
        }

        if (eng->stopRequested &&
            eng->rank0->head == eng->rank0->tail &&
            eng->rank1->head == eng->rank1->tail) {
            break;
        }

        if (!UnfoldWindowPair(*eng->rank0, *eng->rank1)) {
            eng->fatalError = true;
            eng->cv.notify_all();
            break;
        }

        const auto result = StepTaskStream(
            *eng->rank0, *eng->rank1, eng->injectFaultOnce
        );

        if (result == ProgressResult::RETRYABLE_ERROR &&
            eng->rank0->retryCount < eng->maxRetries &&
            RecoverFromFault(*eng->rank0, *eng->rank1)) {
            continue; // 回到循环顶部，从 head 重新展开
        }

        if (result == ProgressResult::ERROR ||
            result == ProgressResult::WAITING ||
            result == ProgressResult::RETRYABLE_ERROR) {
            eng->fatalError = true;
            eng->cv.notify_all();
            break;
        }

        if (result == ProgressResult::COMPLETED) {
            lock.unlock();
            eng->cv.notify_all();
            lock.lock();
        }
    }
}

} // namespace

bool StartAsyncEngine(AsyncEngine& eng, CollComm& rank0,  CollComm& rank1,  std::size_t maxRetries){
    std::lock_guard<std::mutex> lock(eng.mtx); // 拿锁

    if (eng.running || eng.worker.joinable()){
        return false;
    }

    if (!rank0.ready || !rank1.ready ||
        !rank0.config.asyncSubmitEnabled ||
        !rank1.config.asyncSubmitEnabled ||
        rank0.opQueue.empty() || rank1.opQueue.empty()) {
        return false;
    } // 查看两个通信域是否初始化完成，并开启异步提交

    if (rank0.config.group != rank1.config.group ||
        rank0.config.rankSize != 2 || rank1.config.rankSize != 2 ||
        rank0.config.myRank != 0 || rank1.config.myRank != 1) {
        return false;
    } // 当前需要让rank0和rank1执行

    eng.rank0 = &rank0;
    eng.rank1 = &rank1;
    eng.maxRetries = maxRetries;
    eng.stopRequested = false;
    eng.fatalError = false;

    try{
        eng.worker = std::thread(WorkerLoop, &eng);
    }catch(const std::exception&){
        eng.fatalError = true;
        return false;
    }
    eng.running = true;
    return true;
}

bool RunCommEngine(CollComm& rank0, CollComm& rank1, bool& failOnce, std::size_t maxRetries) {
    if (!UnfoldWindowPair(rank0, rank1)) {
        return false;
    }

    while (rank0.head < rank0.tail || rank1.head < rank1.tail) {
        const ProgressResult res = StepTaskStream(rank0, rank1, failOnce);

        if (res == ProgressResult::RETRYABLE_ERROR) {
            if (rank0.retryCount >= maxRetries) {
                return false;
            }
            if (!RecoverFromFault(rank0, rank1) || !UnfoldWindowPair(rank0, rank1)) {
                return false;
            }
            continue;
        }

        if (res == ProgressResult::ERROR || res == ProgressResult::WAITING) {
            return false;
        }

        if (!UnfoldWindowPair(rank0, rank1)) {
            return false;
        }
    }
    return true;
}

bool AsyncSubmitAllReduce(AsyncEngine& eng, const AllReduceParams& p0, const AllReduceParams& p1) {
    std::unique_lock<std::mutex> lock(eng.mtx);
    if(!eng.running ||  eng.stopRequested || eng.fatalError){
        return false;
    }

    eng.cv.wait(lock, [&](){
        const bool space0 = (eng.rank0->tail - eng.rank0->reclaimHead) < eng.rank0->opQueue.size();
        const bool space1 = (eng.rank1->tail - eng.rank1->reclaimHead) < eng.rank1->opQueue.size();
        return eng.fatalError || eng.stopRequested || (space0 && space1);
    });

    if(eng.fatalError || eng.stopRequested){
        return false;
    }

    if (!SubmitAllReduce(*eng.rank0, p0) || !SubmitAllReduce(*eng.rank1, p1)) {
        eng.fatalError = true;
        eng.cv.notify_all();
        return false;
    }

    lock.unlock();       // 先放锁再按门铃，避免后台线程刚醒来又撞上锁
    eng.cv.notify_all(); // 叫醒后台线程干活！
    return true;
}

bool WaitAllCompleted(AsyncEngine& eng){
    std::unique_lock<std::mutex> lock(eng.mtx);
    if(!eng.running && !eng.fatalError){
        return eng.rank0 && eng.rank1 &&
               eng.rank0->head == eng.rank0->tail &&
               eng.rank1->head == eng.rank1->tail;
    }
    eng.cv.wait(lock, [&](){
        return eng.fatalError || (eng.rank0->head == eng.rank0->tail && eng.rank1->head == eng.rank1->tail);
    });

    return !eng.fatalError;
}

void StopAsyncEngine(AsyncEngine& eng) {
    {
        std::lock_guard<std::mutex> lock(eng.mtx);
        eng.stopRequested = true;
    }
    eng.cv.notify_all();
    if(eng.worker.joinable()){
        eng.worker.join();
    }
    std::lock_guard<std::mutex> lock(eng.mtx);
    eng.running = false;
}

AsyncEngine::~AsyncEngine(){
    StopAsyncEngine(*this);
}