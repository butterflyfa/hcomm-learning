#pragma once

#include <cstddef>
#include <condition_variable>
#include <mutex>
#include <thread>
#include "coll_comm.h"

struct AsyncEngine{
    AsyncEngine() = default;
    ~AsyncEngine();
    AsyncEngine(const AsyncEngine&) = delete; // 含锁和线程的对象禁止拷贝, 禁止拷贝函数
    AsyncEngine& operator=(const AsyncEngine&) = delete; // 禁止拷贝对象

    std::vector<CollComm*> ranks;

    std::mutex mtx;                 // 保护队列和四个游标的并发访问
    std::condition_variable cv;     // 门铃：提交新算子、完成回收、关机时互相唤醒
    std::thread worker;             // 后台常驻工作线程

    bool running = false;
    bool stopRequested = false;
    bool fatalError = false;
    bool injectFaultOnce = false;   // 测试开关：让后台线程途中遭遇一次断网并自动恢复
    std::size_t maxRetries = 3;
};


bool WaitAllCompleted(AsyncEngine& eng);
void StopAsyncEngine(AsyncEngine& eng);
bool StartAsyncEngine(AsyncEngine& eng, const std::vector<CollComm*>& ranks, std::size_t maxRetries = 3);
bool AsyncSubmitAllReduce(AsyncEngine& eng, const std::vector<AllReduceParams>& paramsPerRank);

// 驱动通信域执行队列中的全部算子（含故障重放恢复）
bool RunCommEngine(CollComm& rank0, CollComm& rank1, bool& failOnce, std::size_t maxRetries = 3);
bool StartAsyncEngine(AsyncEngine& eng, CollComm& rank0, CollComm& rank1, std::size_t maxRetries = 3);
bool AsyncSubmitAllReduce(AsyncEngine& eng, const AllReduceParams& p0, const AllReduceParams& p1);