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

} // namespace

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
