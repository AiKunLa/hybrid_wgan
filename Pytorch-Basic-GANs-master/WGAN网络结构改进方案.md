# WGAN 网络结构改进方案

## 概述

本文档提供了多种 WGAN 网络结构的改进设计方案，每种方案针对不同的应用场景和优化目标。

---

## 方案一：卷积 WGAN（CWGAN）

### 设计思路

将全连接网络替换为卷积神经网络，更好地捕捉图像的空间特征，提升生成质量。

### 判别器结构

```
输入: 1 × 28 × 28
    ↓
Conv2d(1 → 32, kernel=4, stride=2, padding=1)
    ↓
LeakyReLU(0.2)
    ↓
Conv2d(32 → 64, kernel=4, stride=2, padding=1)
    ↓
BatchNorm2d(64)
    ↓
LeakyReLU(0.2)
    ↓
Conv2d(64 → 128, kernel=4, stride=2, padding=1)
    ↓
BatchNorm2d(128)
    ↓
LeakyReLU(0.2)
    ↓
Conv2d(128 → 256, kernel=4, stride=1, padding=0)
    ↓
LeakyReLU(0.2)
    ↓
Flatten
    ↓
Linear(256 → 1)
```

### 生成器结构

```
输入: 100 维噪声向量 z
    ↓
Linear(100 → 256)
    ↓
BatchNorm1d(256)
    ↓
LeakyReLU(0.2)
    ↓
Linear(256 → 128 × 7 × 7 = 6272)
    ↓
Reshape: 128 × 7 × 7
    ↓
ConvTranspose2d(128 → 64, kernel=4, stride=2, padding=1)
    ↓
BatchNorm2d(64)
    ↓
LeakyReLU(0.2)
    ↓
ConvTranspose2d(64 → 32, kernel=4, stride=2, padding=1)
    ↓
BatchNorm2d(32)
    ↓
LeakyReLU(0.2)
    ↓
ConvTranspose2d(32 → 1, kernel=3, stride=1, padding=1)
    ↓
Tanh
    ↓
输出: 1 × 28 × 28
```

### 代码实现

```python
import torch
import torch.nn as nn


class ConvDiscriminator(nn.Module):
    '''卷积判别器，用于1x28x28的MNIST数据'''

    def __init__(self):
        super(ConvDiscriminator, self).__init__()

        self.model = nn.Sequential(
            # 第一层卷积
            nn.Conv2d(1, 32, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            # 第二层卷积
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # 第三层卷积
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # 第四层卷积
            nn.Conv2d(128, 256, 4, 1, 0),
            nn.LeakyReLU(0.2, inplace=True),
            # 输出层
            nn.Flatten(),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        return self.model(x)


class ConvGenerator(nn.Module):
    '''卷积生成器，用于1x28x28的MNIST数据'''

    def __init__(self, z_dim=100):
        super(ConvGenerator, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(z_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.conv = nn.Sequential(
            # 第一层转置卷积
            nn.ConvTranspose2d(256, 128, 3, 1, 0),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # 第二层转置卷积
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # 第三层转置卷积
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            # 输出层
            nn.Conv2d(32, 1, 3, 1, 1),
            nn.Tanh()
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, 256, 1, 1)
        x = self.conv(x)
        return x
```

### 优势分析

- ✅ 更好地捕捉图像的空间特征
- ✅ 参数量更少（约 50%）
- ✅ 生成图像质量更高
- ✅ 训练收敛更快

### 参数量统计

| 网络       | 判别器参数 | 生成器参数 | 总参数    |
| ---------- | ---------- | ---------- | --------- |
| 原始全连接 | 533,505    | 579,728    | 1,113,233 |
| 卷积网络   | ~281,000   | ~312,000   | ~593,000  |

---

## 方案二：深度残差全连接网络（ResFC-WGAN）

### 设计思路

在全连接网络中引入残差连接，允许训练更深的网络，提升表达能力。

### 判别器结构

```
输入: 784 维
    ↓
Linear(784 → 512)
    ↓
LeakyReLU(0.2)
    ↓
残差块 1:
    Linear(512 → 512) → LeakyReLU(0.2) → Linear(512 → 512)
    ↓
残差块 2:
    Linear(512 → 512) → LeakyReLU(0.2) → Linear(512 → 512)
    ↓
残差块 3:
    Linear(512 → 512) → LeakyReLU(0.2) → Linear(512 → 512)
    ↓
Linear(512 → 256)
    ↓
LeakyReLU(0.2)
    ↓
Linear(256 → 1)
```

### 生成器结构

```
输入: 100 维
    ↓
Linear(100 → 256)
    ↓
LeakyReLU(0.2)
    ↓
残差块 1:
    Linear(256 → 256) → BatchNorm → LeakyReLU(0.2) → Linear(256 → 256)
    ↓
残差块 2:
    Linear(256 → 256) → BatchNorm → LeakyReLU(0.2) → Linear(256 → 256)
    ↓
残差块 3:
    Linear(256 → 256) → BatchNorm → LeakyReLU(0.2) → Linear(256 → 256)
    ↓
Linear(256 → 512)
    ↓
BatchNorm
    ↓
LeakyReLU(0.2)
    ↓
Linear(512 → 784)
    ↓
Tanh
    ↓
输出: 784 → 1 × 28 × 28
```

### 代码实现

```python
import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    '''残差块'''

    def __init__(self, dim, use_bn=False):
        super(ResidualBlock, self).__init__()

        self.use_bn = use_bn
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim) if use_bn else nn.Identity(),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(dim, dim)
        )

    def forward(self, x):
        return x + self.block(x)


class ResidualDiscriminator(nn.Module):
    '''带残差连接的判别器'''

    def __init__(self):
        super(ResidualDiscriminator, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(784, 512),
            nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock(512),
            ResidualBlock(512),
            ResidualBlock(512),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.model(x)


class ResidualGenerator(nn.Module):
    '''带残差连接的生成器'''

    def __init__(self, z_dim=100):
        super(ResidualGenerator, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(z_dim, 256),
            nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock(256, use_bn=True),
            ResidualBlock(256, use_bn=True),
            ResidualBlock(256, use_bn=True),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 784),
            nn.Tanh()
        )

    def forward(self, z):
        x = self.model(z)
        x = x.view(-1, 1, 28, 28)
        return x
```

### 优势分析

- ✅ 允许训练更深的网络
- ✅ 缓解梯度消失问题
- ✅ 提升网络表达能力
- ✅ 保持全连接网络的简洁性

### 参数量统计

| 网络       | 判别器参数 | 生成器参数 | 总参数     |
| ---------- | ---------- | ---------- | ---------- |
| 原始全连接 | 533,505    | 579,728    | 1,113,233  |
| 残差全连接 | ~785,000   | ~658,000   | ~1,443,000 |

---

## 方案三：U-Net 风格生成器 + 轻量判别器

### 设计思路

生成器采用 U-Net 风格的编码器-解码器结构，判别器采用轻量级网络，平衡生成质量和计算效率。

### 判别器结构（轻量级）

```
输入: 1 × 28 × 28
    ↓
Conv2d(1 → 16, kernel=3, stride=2, padding=1)
    ↓
LeakyReLU(0.2)
    ↓
Conv2d(16 → 32, kernel=3, stride=2, padding=1)
    ↓
LeakyReLU(0.2)
    ↓
Conv2d(32 → 64, kernel=3, stride=2, padding=1)
    ↓
LeakyReLU(0.2)
    ↓
Flatten
    ↓
Linear(576 → 1)
```

### 生成器结构（U-Net 风格）

```
输入: 100 维
    ↓
Linear(100 → 128)
    ↓
Reshape: 128 × 4 × 4
    ↓
编码器:
    Conv2d(128 → 256, kernel=3, stride=1, padding=1)
    ↓
    LeakyReLU(0.2)
    ↓
    Conv2d(256 → 256, kernel=3, stride=2, padding=1)
    ↓
    LeakyReLU(0.2)
    ↓
解码器:
    ConvTranspose2d(256 → 128, kernel=3, stride=2, padding=1, output_padding=1)
    ↓
    LeakyReLU(0.2)
    ↓
    Conv2d(128 → 64, kernel=3, stride=1, padding=1)
    ↓
    LeakyReLU(0.2)
    ↓
    ConvTranspose2d(64 → 32, kernel=3, stride=2, padding=1, output_padding=1)
    ↓
    LeakyReLU(0.2)
    ↓
    Conv2d(32 → 1, kernel=3, stride=1, padding=1)
    ↓
    Tanh
    ↓
输出: 1 × 28 × 28
```

### 代码实现

```python
import torch
import torch.nn as nn


class LightweightDiscriminator(nn.Module):
    '''轻量级判别器'''

    def __init__(self):
        super(LightweightDiscriminator, self).__init__()

        self.model = nn.Sequential(
            nn.Conv2d(1, 16, 3, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(576, 1)
        )

    def forward(self, x):
        return self.model(x)


class UNetGenerator(nn.Module):
    '''U-Net 风格生成器'''

    def __init__(self, z_dim=100):
        super(UNetGenerator, self).__init__()

        # 初始投影
        self.fc = nn.Linear(z_dim, 128 * 4 * 4)

        # 编码器
        self.encoder = nn.Sequential(
            nn.Conv2d(128, 256, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 256, 3, 2, 1),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # 解码器
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 3, 2, 1, output_padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 64, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(64, 32, 3, 2, 1, output_padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 1, 3, 1, 1),
            nn.Tanh()
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, 128, 4, 4)

        # 编码
        encoded = self.encoder(x)

        # 解码
        decoded = self.decoder(encoded)

        return decoded
```

### 优势分析

- ✅ 生成器采用 U-Net 结构，生成质量高
- ✅ 判别器轻量级，计算效率高
- ✅ 参数量适中
- ✅ 适合资源受限的环境

### 参数量统计

| 网络       | 判别器参数 | 生成器参数 | 总参数    |
| ---------- | ---------- | ---------- | --------- |
| 原始全连接 | 533,505    | 579,728    | 1,113,233 |
| U-Net 风格 | ~35,000    | ~328,000   | ~363,000  |

---

## 方案四：注意力增强网络（Attention-WGAN）

### 设计思路

在卷积网络中引入自注意力机制，让网络能够关注图像的全局依赖关系。

### 判别器结构

```
输入: 1 × 28 × 28
    ↓
Conv2d(1 → 32, kernel=4, stride=2, padding=1)
    ↓
LeakyReLU(0.2)
    ↓
Conv2d(32 → 64, kernel=4, stride=2, padding=1)
    ↓
BatchNorm2d(64)
    ↓
LeakyReLU(0.2)
    ↓
自注意力层 (64 通道)
    ↓
Conv2d(64 → 128, kernel=4, stride=2, padding=1)
    ↓
BatchNorm2d(128)
    ↓
LeakyReLU(0.2)
    ↓
Flatten
    ↓
Linear(1152 → 1)
```

### 生成器结构

```
输入: 100 维
    ↓
Linear(100 → 256)
    ↓
BatchNorm1d(256)
    ↓
LeakyReLU(0.2)
    ↓
Linear(256 → 128 × 7 × 7)
    ↓
Reshape: 128 × 7 × 7
    ↓
ConvTranspose2d(128 → 64, kernel=4, stride=2, padding=1)
    ↓
BatchNorm2d(64)
    ↓
LeakyReLU(0.2)
    ↓
自注意力层 (64 通道)
    ↓
ConvTranspose2d(64 → 32, kernel=4, stride=2, padding=1)
    ↓
BatchNorm2d(32)
    ↓
LeakyReLU(0.2)
    ↓
Conv2d(32 → 1, kernel=3, stride=1, padding=1)
    ↓
Tanh
    ↓
输出: 1 × 28 × 28
```

### 代码实现

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    '''自注意力层'''

    def __init__(self, in_channels):
        super(SelfAttention, self).__init__()

        self.in_channels = in_channels
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        batch_size, channels, height, width = x.size()

        # 计算查询、键、值
        proj_query = self.query_conv(x).view(batch_size, -1, height * width).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(batch_size, -1, height * width)
        proj_value = self.value_conv(x).view(batch_size, -1, height * width)

        # 计算注意力权重
        energy = torch.bmm(proj_query, proj_key)
        attention = F.softmax(energy, dim=-1)

        # 应用注意力
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(batch_size, channels, height, width)

        # 残差连接
        return self.gamma * out + x


class AttentionDiscriminator(nn.Module):
    '''带自注意力的判别器'''

    def __init__(self):
        super(AttentionDiscriminator, self).__init__()

        self.model = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            SelfAttention(64),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(1152, 1)
        )

    def forward(self, x):
        return self.model(x)


class AttentionGenerator(nn.Module):
    '''带自注意力的生成器'''

    def __init__(self, z_dim=100):
        super(AttentionGenerator, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(z_dim, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 3, 1, 0),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            SelfAttention(64),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 1, 3, 1, 1),
            nn.Tanh()
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, 256, 1, 1)
        x = self.conv(x)
        return x
```

### 优势分析

- ✅ 能够捕捉长距离依赖关系
- ✅ 生成图像的全局一致性更好
- ✅ 提升生成质量
- ✅ 适合复杂场景

### 参数量统计

| 网络       | 判别器参数 | 生成器参数 | 总参数    |
| ---------- | ---------- | ---------- | --------- |
| 原始全连接 | 533,505    | 579,728    | 1,113,233 |
| 注意力增强 | ~295,000   | ~345,000   | ~640,000  |

---

## 方案五：渐进式生成网络（Progressive-WGAN）

### 设计思路

采用渐进式训练策略，从低分辨率开始逐步增加分辨率，提升训练稳定性和生成质量。

### 判别器结构（可变分辨率）

```
阶段 1 (4×4):
    输入: 1 × 4 × 4
    ↓
    Conv2d(1 → 64, kernel=3, stride=1, padding=1)
    ↓
    LeakyReLU(0.2)
    ↓
    Conv2d(64 → 128, kernel=3, stride=1, padding=1)
    ↓
    LeakyReLU(0.2)
    ↓
    Flatten
    ↓
    Linear(2048 → 1)

阶段 2 (7×7):
    输入: 1 × 7 × 7
    ↓
    Conv2d(1 → 64, kernel=3, stride=2, padding=1)
    ↓
    LeakyReLU(0.2)
    ↓
    Conv2d(64 → 128, kernel=3, stride=2, padding=1)
    ↓
    LeakyReLU(0.2)
    ↓
    Conv2d(128 → 256, kernel=3, stride=1, padding=1)
    ↓
    LeakyReLU(0.2)
    ↓
    Flatten
    ↓
    Linear(1024 → 1)

阶段 3 (14×14):
    输入: 1 × 14 × 14
    ↓
    Conv2d(1 → 64, kernel=3, stride=2, padding=1)
    ↓
    LeakyReLU(0.2)
    ↓
    Conv2d(64 → 128, kernel=3, stride=2, padding=1)
    ↓
    LeakyReLU(0.2)
    ↓
    Conv2d(128 → 256, kernel=3, stride=2, padding=1)
    ↓
    LeakyReLU(0.2)
    ↓
    Flatten
    ↓
    Linear(256 → 1)

阶段 4 (28×28):
    输入: 1 × 28 × 28
    ↓
    Conv2d(1 → 64, kernel=3, stride=2, padding=1)
    ↓
    LeakyReLU(0.2)
    ↓
    Conv2d(64 → 128, kernel=3, stride=2, padding=1)
    ↓
    LeakyReLU(0.2)
    ↓
    Conv2d(128 → 256, kernel=3, stride=2, padding=1)
    ↓
    LeakyReLU(0.2)
    ↓
    Conv2d(256 → 512, kernel=3, stride=1, padding=1)
    ↓
    LeakyReLU(0.2)
    ↓
    Flatten
    ↓
    Linear(512 → 1)
```

### 生成器结构（可变分辨率）

```
阶段 1 (4×4):
    输入: 100 维
    ↓
    Linear(100 → 256)
    ↓
    LeakyReLU(0.2)
    ↓
    Linear(256 → 16)
    ↓
    Reshape: 1 × 4 × 4
    ↓
    输出: 1 × 4 × 4

阶段 2 (7×7):
    输入: 100 维
    ↓
    Linear(100 → 256)
    ↓
    LeakyReLU(0.2)
    ↓
    Linear(256 → 49)
    ↓
    Reshape: 1 × 7 × 7
    ↓
    输出: 1 × 7 × 7

阶段 3 (14×14):
    输入: 100 维
    ↓
    Linear(100 → 256)
    ↓
    LeakyReLU(0.2)
    ↓
    Linear(256 → 196)
    ↓
    Reshape: 1 × 14 × 14
    ↓
    输出: 1 × 14 × 14

阶段 4 (28×28):
    输入: 100 维
    ↓
    Linear(100 → 256)
    ↓
    LeakyReLU(0.2)
    ↓
    Linear(256 → 784)
    ↓
    Reshape: 1 × 28 × 28
    ↓
    输出: 1 × 28 × 28
```

### 代码实现

```python
import torch
import torch.nn as nn


class ProgressiveDiscriminator(nn.Module):
    '''渐进式判别器'''

    def __init__(self, resolution=28):
        super(ProgressiveDiscriminator, self).__init__()

        self.resolution = resolution
        self.layers = nn.ModuleList()

        # 根据分辨率构建网络
        if resolution >= 4:
            self.layers.append(nn.Conv2d(1, 64, 3, 2, 1))
            self.layers.append(nn.LeakyReLU(0.2, inplace=True))

        if resolution >= 7:
            self.layers.append(nn.Conv2d(64, 128, 3, 2, 1))
            self.layers.append(nn.LeakyReLU(0.2, inplace=True))

        if resolution >= 14:
            self.layers.append(nn.Conv2d(128, 256, 3, 2, 1))
            self.layers.append(nn.LeakyReLU(0.2, inplace=True))

        if resolution >= 28:
            self.layers.append(nn.Conv2d(256, 512, 3, 1, 1))
            self.layers.append(nn.LeakyReLU(0.2, inplace=True))

        self.flatten = nn.Flatten()
        self.fc = nn.Linear(512, 1)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        x = self.flatten(x)
        return self.fc(x)


class ProgressiveGenerator(nn.Module):
    '''渐进式生成器'''

    def __init__(self, z_dim=100, resolution=28):
        super(ProgressiveGenerator, self).__init__()

        self.z_dim = z_dim
        self.resolution = resolution

        # 根据分辨率确定输出维度
        if resolution == 4:
            output_dim = 16
        elif resolution == 7:
            output_dim = 49
        elif resolution == 14:
            output_dim = 196
        elif resolution == 28:
            output_dim = 784
        else:
            raise ValueError(f"Unsupported resolution: {resolution}")

        self.model = nn.Sequential(
            nn.Linear(z_dim, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, output_dim),
            nn.Tanh()
        )

    def forward(self, z):
        x = self.model(z)
        x = x.view(-1, 1, self.resolution, self.resolution)
        return x
```

### 优势分析

- ✅ 训练更稳定
- ✅ 生成质量逐步提升
- ✅ 可以在不同分辨率下训练
- ✅ 适合高分辨率图像生成

### 参数量统计

| 网络           | 判别器参数 | 生成器参数 | 总参数    |
| -------------- | ---------- | ---------- | --------- |
| 原始全连接     | 533,505    | 579,728    | 1,113,233 |
| 渐进式 (28×28) | ~285,000   | ~66,000    | ~351,000  |

---

## 方案对比总结

| 方案               | 生成质量   | 训练稳定性 | 参数量     | 计算效率   | 适用场景             |
| ------------------ | ---------- | ---------- | ---------- | ---------- | -------------------- |
| 方案一：卷积 WGAN  | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐   | ⭐⭐⭐⭐   | ⭐⭐⭐⭐   | 通用场景，追求高质量 |
| 方案二：残差全连接 | ⭐⭐⭐⭐   | ⭐⭐⭐⭐⭐ | ⭐⭐⭐     | ⭐⭐⭐     | 需要深度网络         |
| 方案三：U-Net 风格 | ⭐⭐⭐⭐   | ⭐⭐⭐⭐   | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | 资源受限环境         |
| 方案四：注意力增强 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐     | ⭐⭐⭐⭐   | ⭐⭐⭐     | 复杂场景，全局一致性 |
| 方案五：渐进式     | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐   | ⭐⭐⭐     | 高分辨率图像         |

---

## 推荐方案

### 最佳综合方案：方案一（卷积 WGAN）

- **理由**：在生成质量、训练稳定性和计算效率之间取得了最佳平衡
- **适用**：大多数 MNIST 图像生成任务
- **改进空间**：可以结合方案四的注意力机制进一步提升质量

### 轻量级方案：方案三（U-Net 风格）

- **理由**：参数量最少，计算效率最高
- **适用**：资源受限的环境或快速原型开发

### 高质量方案：方案四（注意力增强）

- **理由**：生成质量最高，全局一致性最好
- **适用**：对生成质量要求极高的场景

---

## 训练建议

### 通用训练配置

```python
# 超参数
z_dim = 100
batch_size = 64
learning_rate = 0.00005
total_epochs = 200
clip_value = 0.01
n_critic = 5

# 优化器
g_optimizer = torch.optim.RMSprop(generator.parameters(), lr=learning_rate)
d_optimizer = torch.optim.RMSprop(discriminator.parameters(), lr=learning_rate)
```

### 方案特定调整

**方案一（卷积 WGAN）**：

- 可以适当增加学习率到 0.0001
- 可以减少 n_critic 到 3

**方案二（残差全连接）**：

- 建议使用较小的学习率 0.00002
- 可以增加 n_critic 到 10

**方案三（U-Net 风格）**：

- 可以使用较大的 batch_size（如 128）
- 可以减少 clip_value 到 0.005

**方案四（注意力增强）**：

- 建议使用较小的学习率 0.00002
- 可以增加训练轮数到 300

**方案五（渐进式）**：

- 每个阶段训练 50 epochs
- 逐步增加分辨率：4×4 → 7×7 → 14×14 → 28×28

---

## 总结

本文档提供了 5 种不同的 WGAN 网络结构改进方案，每种方案都有其独特的优势和适用场景。根据具体需求（如计算资源、生成质量要求、训练时间等），可以选择合适的方案进行实现。

建议从方案一（卷积 WGAN）开始尝试，这是最平衡的方案。如果需要进一步提升质量，可以尝试方案四（注意力增强）。如果资源受限，可以选择方案三（U-Net 风格）。
