import copy
import ctypes
import torch
from pathlib import Path
import torch.nn.functional as F

model0 = torch.nn.Linear(4, 2)
model1 = copy.deepcopy(model0)

x = torch.randn(8, 4)
target = torch.randn(8, 2)

loss0 = F.mse_loss(model0(x[:4]), target[:4])
loss1 = F.mse_loss(model1(x[4:]), target[4:])

loss0.backward()
loss1.backward()

grad0 = torch.cat([model0.weight.grad.flatten(), model0.bias.grad])
grad1 = torch.cat([model1.weight.grad.flatten(), model1.bias.grad])

lib = ctypes.CDLL(str(Path(__file__).with_name("dp_bridge.dll").resolve()))

all_reduce = lib.AllReduceFP32
all_reduce.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_size_t]
all_reduce.restype = ctypes.c_int

out0 = torch.empty_like(grad0)
out1 = torch.empty_like(grad1)

status = all_reduce(
    grad0.data_ptr(), grad1.data_ptr(),
    out0.data_ptr(), out1.data_ptr(),
    grad0.numel(),
)
if status != 0:
    raise RuntimeError("C++ AllReduce failed")

for model, summed_grad in [(model0, out0), (model1, out1)]:
    avg_grad = summed_grad / 2
    n = model.weight.numel() # 权重元素的个数

    model.weight.grad.copy_(avg_grad[:n].reshape_as(model.weight))
    model.bias.grad.copy_(avg_grad[n:].reshape_as(model.bias))

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    optimizer.step()