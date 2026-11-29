#pragma once

#include <cstddef>
#include "coll_comm.h"

// 驱动通信域执行队列中的全部算子（含故障重放恢复）
bool RunCommEngine(CollComm& rank0, CollComm& rank1, bool& failOnce, std::size_t maxRetries = 3);
