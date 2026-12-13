import os
import time
import torch
import torch.distributed as dist


def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(rank)

    n = 16 * 1024 * 1024  # 64 MB FP32
    x = torch.full((n,), 1.5 if rank == 0 else 2.5, dtype=torch.float32, device=f"cuda:{rank}")

    # warmup
    for _ in range(5):
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()
    dist.barrier()

    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    avg_ms = (t1 - t0) * 1000.0 / iters
    alg_bw = (n * 4 / 1e9) / (avg_ms / 1e3)
    if rank == 0:
        print(f"[PyTorch NCCL 64MB] avg={avg_ms:.2f} ms | AlgBW={alg_bw:.2f} GB/s")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
