#include "async_engine.h"

extern "C" __declspec(dllexport) // 给dll文件提供一个名为AllReduceFP32的入口
int AllReduceFP32(const float* grad0, const float* grad1,  float* out0, float* out1, std::size_t count) {
        
    try {
        // 当前引擎把输入平分成两段，要求元素个数为偶数。
        if (count % 2 != 0) {
            return 1;
        }
        if (count > 0 && (!grad0 || !grad1 || !out0 || !out1)) {
            return 1;
        }

        CollComm rank0, rank1;
        if (!InitComm({"dp_group", 0, 2, 2, true}, rank0) || !InitComm({"dp_group", 1, 2, 2, true}, rank1)){
            return 1;
        }

        AsyncEngine eng;
        if(!StartAsyncEngine(eng, rank0, rank1)){
            return 1;
        }

        if (!AsyncSubmitAllReduce(eng,
                {grad0, out0, count, ReduceOp::SUM},
                {grad1, out1, count, ReduceOp::SUM})) {
            return 1;
        }

        const bool completed = WaitAllCompleted(eng);
        StopAsyncEngine(eng);
        return completed ? 0 :1;
    }catch(...){
        return 1;
    }
}