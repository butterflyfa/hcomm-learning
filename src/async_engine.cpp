#include <exception>
#include "async_engine.h"

namespace {

bool AllIdle(const std::vector<CollComm*>& ranks) {
    for (const CollComm* c : ranks) {
        if (c->head < c->tail) {
            return false;
        }
    }
    return true;
}

bool AllHaveSpace(const std::vector<CollComm*>& ranks) {
    for (const CollComm* c : ranks) {
        if ((c->tail - c->reclaimHead) >= c->opQueue.size()) {
            return false;
        }
    }
    return true;
}

bool UnfoldWindowAll(const std::vector<CollComm*>& ranks) {
    while (true) {
        const bool first = TryUnfoldNext(*ranks[0]);
        for (std::size_t r = 1; r < ranks.size(); ++r) {
            if (TryUnfoldNext(*ranks[r]) != first) {
                return false; // 各卡展开进度不一致，属异常状态
            }
        }
        if (!first) {
            return true; // 全部达到窗口上限或暂无待展开算子
        }
    }
}

void WorkerLoop(AsyncEngine* eng){
    std::unique_lock<std::mutex> lock(eng->mtx); // 若主线程还拿着锁 则等待
    while(true){
        while (!eng->stopRequested && !eng->fatalError && AllIdle(eng->ranks)) {
            eng->cv.wait(lock);
        }

        if (eng->fatalError || (eng->stopRequested && AllIdle(eng->ranks))) {
            break;
        }

        if (!UnfoldWindowAll(eng->ranks)) {
            eng->fatalError = true;
            eng->cv.notify_all();
            break;
        }

        const auto result = StepTaskStream(eng->ranks, eng->injectFaultOnce);

        if (result == ProgressResult::RETRYABLE_ERROR &&
            eng->ranks[0]->retryCount < eng->maxRetries &&
            RecoverFromFault(eng->ranks)) {
            continue;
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

bool StartAsyncEngine(AsyncEngine& eng, const std::vector<CollComm*>& ranks,  std::size_t maxRetries){
    std::lock_guard<std::mutex> lock(eng.mtx); // 拿锁

    if (eng.running || eng.worker.joinable() || ranks.size() < 2 || !ranks[0]) {
        return false;
    }

    const std::string& group = ranks[0]->config.group;
    for (std::size_t r = 0; r < ranks.size(); ++r) {
        const CollComm* c = ranks[r];
        if (!c || !c->ready || !c->config.asyncSubmitEnabled || c->opQueue.empty() ||
            c->config.group != group ||
            c->config.rankSize != static_cast<int>(ranks.size()) ||
            c->config.myRank != static_cast<int>(r)) {
            return false;
        }
    }

    eng.ranks = ranks;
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

bool RunCommEngine(const std::vector<CollComm*>& ranks, bool& failOnce, std::size_t maxRetries) {
    if (!UnfoldWindowAll(ranks)) {
        return false;
    }

    while (!AllIdle(ranks)) {
        const ProgressResult res = StepTaskStream(ranks, failOnce);
        if (res == ProgressResult::RETRYABLE_ERROR) {
            if (ranks[0]->retryCount >= maxRetries) {
                return false;
            }
            if (!RecoverFromFault(ranks) || !UnfoldWindowAll(ranks)) {
                return false;
            }
            continue;
        }
        if (res == ProgressResult::ERROR || res == ProgressResult::WAITING) {
            return false;
        }
        if (!UnfoldWindowAll(ranks)) {
            return false;
        }
    }
    return true;
}

bool AsyncSubmitAllReduce(AsyncEngine& eng, const std::vector<AllReduceParams>& paramsPerRank) {
    std::unique_lock<std::mutex> lock(eng.mtx);
    if (!eng.running || eng.stopRequested || eng.fatalError ||
        paramsPerRank.size() != eng.ranks.size()) {
        return false;
    }

    while (!eng.fatalError && !eng.stopRequested && !AllHaveSpace(eng.ranks)) {
        eng.cv.wait(lock);
    }
    if (eng.fatalError || eng.stopRequested) {
        return false;
    }
    for (std::size_t r = 0; r < eng.ranks.size(); ++r) {
        if (!SubmitAllReduce(*eng.ranks[r], paramsPerRank[r])) {
            eng.fatalError = true;
            eng.cv.notify_all();
            return false;
        }
    }
    lock.unlock();
    eng.cv.notify_all();
    return true;
}

bool WaitAllCompleted(AsyncEngine& eng) {
    std::unique_lock<std::mutex> lock(eng.mtx);
    if (!eng.running && !eng.fatalError) {
        return !eng.ranks.empty() && AllIdle(eng.ranks);
    }
    while (!eng.fatalError && !AllIdle(eng.ranks)) {
        eng.cv.wait(lock);
    }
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

// 保留双卡便捷重载，兼容 dp_bridge.cpp 等旧代码
bool StartAsyncEngine(AsyncEngine& eng, CollComm& rank0, CollComm& rank1, std::size_t maxRetries) {
    return StartAsyncEngine(eng, std::vector<CollComm*>{&rank0, &rank1}, maxRetries);
}
bool AsyncSubmitAllReduce(AsyncEngine& eng, const AllReduceParams& p0, const AllReduceParams& p1) {
    return AsyncSubmitAllReduce(eng, std::vector<AllReduceParams>{p0, p1});
}