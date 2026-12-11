import torch
import torch.nn.functional as F

# [B, C, H, W]
v = torch.tensor(
    [[[[10., 20.],
       [30., 50.]]]],
    requires_grad=True
)

# 实际像素坐标
x, y = 0.25, 0.6
H, W = 2, 2

# 转换到归一化坐标
gx = 2 * (x + 0.5) / W - 1
gy = 2 * (y + 0.5) / H - 1

grid = torch.tensor(
    [[[[gx, gy]]]],
    requires_grad=True
)

# Forward
s = F.grid_sample(
    v, grid,
    mode='bilinear',
    align_corners=False
)

# Backward
s.sum().backward()

print("采样结果:", s)
print("特征梯度:", v.grad)
print("坐标梯度:", grid.grad)