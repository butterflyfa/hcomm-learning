import copy

import torch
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

print("rank 0:", grad0)
print("rank 1:", grad1)