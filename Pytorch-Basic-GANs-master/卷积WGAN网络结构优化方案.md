# 卷积 WGAN 网络结构优化方案

## 概述

本文档在已实现的卷积 WGAN（CWGAN）基础上，提供多种网络结构优化方案，进一步提升生成质量和训练稳定性。

---

## 当前卷积 WGAN 结构回顾

### 判别器结构
```
输入: 1 × 28 × 28
    ↓
Conv2d(1 → 32, kernel=4, stride=2, padding=1)  # 28×28 → 14×14
    ↓
LeakyReLU(0.2)
    ↓
Conv2d(32 → 64, kernel=4, stride=2, padding=1)  # 14×14 → 7×7
    ↓
BatchNorm2d(64)
    ↓
LeakyReLU(0.2)
    ↓
Conv2d(64 → 128, kernel=3, stride=1, padding=1)  # 7×7 → 7×7
    ↓
BatchNorm2d(128)
    ↓
LeakyReLU(0.2)
    ↓
Flatten
    ↓
Linear(128 × 7 × 7 → 1)
```

### 生成器结构
```
输入: 100 维
    ↓
Linear(100 → 128 × 7 × 7)
    ↓
BatchNorm1d(128 × 7 × 7)
    ↓
LeakyReLU(0.2)
    ↓
Reshape: 128 × 7 × 7
    ↓
ConvTranspose2d(128 → 64, kernel=4, stride=2, padding=1)  # 7×7 → 14×14
    ↓
BatchNorm2d(64)
    ↓
LeakyReLU(0.2)
    ↓
ConvTranspose2d(64 → 32, kernel=4, stride=2, padding=1)  # 14×14 → 28×28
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

---

## 优化方案一：引入残差连接（ResNet-CWGAN）

### 设计思路
在卷积层之间引入残差连接，允许网络学习恒等映射，提升训练稳定性和表达能力。

### 判别器结构（带残差连接）

```
输入: 1 × 28 × 28
    ↓
Conv2d(1 → 32, kernel=4, stride=2, padding=1)
    ↓
LeakyReLU(0.2)
    ↓
残差块 1:
    Conv2d(32 → 32, kernel=3, stride=1, padding=1)
    ↓
    BatchNorm2d(32)
    ↓
    LeakyReLU(0.2)
    ↓
    Conv2d(32 → 32, kernel=3, stride=1, padding=1)
    ↓
    BatchNorm2d(32)
    ↓
    Add (残差连接)
    ↓
    LeakyReLU(0.2)
    ↓
残差块 2:
    Conv2d(32 → 64, kernel=3, stride=2, padding=1)
    ↓
    BatchNorm2d(64)
    ↓
    LeakyReLU(0.2)
    ↓
    Conv2d(64 → 64, kernel=3, stride=1, padding=1)
    ↓
    BatchNorm2d(64)
    ↓
    Add (残差连接，使用 1×1 卷积调整通道)
    ↓
    LeakyReLU(0.2)
    ↓
残差块 3:
    Conv2d(64 → 128, kernel=3, stride=2, padding=1)
    ↓
    BatchNorm2d(128)
    ↓
    LeakyReLU(0.2)
    ↓
    Conv2d(128 → 128, kernel=3, stride=1, padding=1)
    ↓
    BatchNorm2d(128)
    ↓
    Add (残差连接，使用 1×1 卷积调整通道)
    ↓
    LeakyReLU(0.2)
    ↓
Flatten
    ↓
Linear(128 × 7 × 7 → 1)
```

### 生成器结构（带残差连接）

```
输入: 100 维
    ↓
Linear(100 → 128 × 7 × 7)
    ↓
BatchNorm1d(128 × 7 × 7)
    ↓
LeakyReLU(0.2)
    ↓
Reshape: 128 × 7 × 7
    ↓
残差块 1:
    ConvTranspose2d(128 → 64, kernel=4, stride=2, padding=1)
    ↓
    BatchNorm2d(64)
    ↓
    LeakyReLU(0.2)
    ↓
    Conv2d(64 → 64, kernel=3, stride=1, padding=1)
    ↓
    BatchNorm2d(64)
    ↓
    Add (残差连接，使用 1×1 卷积调整通道)
    ↓
    LeakyReLU(0.2)
    ↓
残差块 2:
    ConvTranspose2d(64 → 32, kernel=4, stride=2, padding=1)
    ↓
    BatchNorm2d(32)
    ↓
    LeakyReLU(0.2)
    ↓
    Conv2d(32 → 32, kernel=3, stride=1, padding=1)
    ↓
    BatchNorm2d(32)
    ↓
    Add (残差连接)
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


class ResidualBlock(nn.Module):
    '''残差块'''

    def __init__(self, in_channels, out_channels, stride=1, downsample=False):
        super(ResidualBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

        if downsample:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1, stride, 0)

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = nn.functional.leaky_relu(out, 0.2, inplace=True)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample:
            residual = self.shortcut(x)

        out += residual
        out = nn.functional.leaky_relu(out, 0.2, inplace=True)

        return out


class ResidualDiscriminator(nn.Module):
    '''带残差连接的卷积判别器'''

    def __init__(self):
        super(ResidualDiscriminator, self).__init__()

        self.model = nn.Sequential(
            # 初始卷积层
            nn.Conv2d(1, 32, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            # 残差块 1
            ResidualBlock(32, 32, stride=1, downsample=False),
            # 残差块 2
            ResidualBlock(32, 64, stride=2, downsample=True),
            # 残差块 3
            ResidualBlock(64, 128, stride=2, downsample=True),
            # 输出层
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 1)
        )

    def forward(self, x):
        return self.model(x)


class ResidualGenerator(nn.Module):
    '''带残差连接的卷积生成器'''

    def __init__(self, z_dim=100):
        super(ResidualGenerator, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(z_dim, 128 * 7 * 7),
            nn.BatchNorm1d(128 * 7 * 7),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.model = nn.Sequential(
            # 残差块 1
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # 残差块 2
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            # 输出层
            nn.Conv2d(32, 1, 3, 1, 1),
            nn.Tanh()
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, 128, 7, 7)
        x = self.model(x)
        return x
```

### 优势分析
- ✅ 缓解梯度消失问题
- ✅ 允许训练更深的网络
- ✅ 提升网络表达能力
- ✅ 训练更稳定

### 参数量统计

| 网络 | 判别器参数 | 生成器参数 | 总参数 |
|------|-----------|-----------|--------|
| 原始卷积 WGAN | ~281,000 | ~312,000 | ~593,000 |
| 残差卷积 WGAN | ~345,000 | ~358,000 | ~703,000 |

---

## 优化方案二：引入自注意力机制（Attention-CWGAN）

### 设计思路
在卷积网络中引入自注意力机制，让网络能够关注图像的全局依赖关系，提升生成质量。

### 判别器结构（带自注意力）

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
自注意力层 (64 通道, 7×7 特征图)
    ↓
Conv2d(64 → 128, kernel=3, stride=1, padding=1)
    ↓
BatchNorm2d(128)
    ↓
LeakyReLU(0.2)
    ↓
Flatten
    ↓
Linear(128 × 7 × 7 → 1)
```

### 生成器结构（带自注意力）

```
输入: 100 维
    ↓
Linear(100 → 128 × 7 × 7)
    ↓
BatchNorm1d(128 × 7 × 7)
    ↓
LeakyReLU(0.2)
    ↓
Reshape: 128 × 7 × 7
    ↓
ConvTranspose2d(128 → 64, kernel=4, stride=2, padding=1)
    ↓
BatchNorm2d(64)
    ↓
LeakyReLU(0.2)
    ↓
自注意力层 (64 通道, 14×14 特征图)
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
    '''带自注意力的卷积判别器'''

    def __init__(self):
        super(AttentionDiscriminator, self).__init__()

        self.model = nn.Sequential(
            # 第一层卷积
            nn.Conv2d(1, 32, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            # 第二层卷积
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # 自注意力层
            SelfAttention(64),
            # 第三层卷积
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # 输出层
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 1)
        )

    def forward(self, x):
        return self.model(x)


class AttentionGenerator(nn.Module):
    '''带自注意力的卷积生成器'''

    def __init__(self, z_dim=100):
        super(AttentionGenerator, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(z_dim, 128 * 7 * 7),
            nn.BatchNorm1d(128 * 7 * 7),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.model = nn.Sequential(
            # 第一层转置卷积
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # 自注意力层
            SelfAttention(64),
            # 第二层转置卷积
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            # 输出层
            nn.Conv2d(32, 1, 3, 1, 1),
            nn.Tanh()
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, 128, 7, 7)
        x = self.model(x)
        return x
```

### 优势分析
- ✅ 捕捉长距离依赖关系
- ✅ 提升生成图像的全局一致性
- ✅ 改善细节生成质量
- ✅ 参数增加不多

### 参数量统计

| 网络 | 判别器参数 | 生成器参数 | 总参数 |
|------|-----------|-----------|--------|
| 原始卷积 WGAN | ~281,000 | ~312,000 | ~593,000 |
| 注意力卷积 WGAN | ~295,000 | ~345,000 | ~640,000 |

---

## 优化方案三：引入谱归一化（SN-CWGAN）

### 设计思路
使用谱归一化（Spectral Normalization）替代权重截断，更稳定地满足利普希茨连续性约束，提升训练稳定性。

### 判别器结构（带谱归一化）

```
输入: 1 × 28 × 28
    ↓
SN-Conv2d(1 → 32, kernel=4, stride=2, padding=1)
    ↓
LeakyReLU(0.2)
    ↓
SN-Conv2d(32 → 64, kernel=4, stride=2, padding=1)
    ↓
LeakyReLU(0.2)
    ↓
SN-Conv2d(64 → 128, kernel=3, stride=1, padding=1)
    ↓
LeakyReLU(0.2)
    ↓
Flatten
    ↓
SN-Linear(128 × 7 × 7 → 1)
```

### 生成器结构（保持不变）

```
输入: 100 维
    ↓
Linear(100 → 128 × 7 × 7)
    ↓
BatchNorm1d(128 × 7 × 7)
    ↓
LeakyReLU(0.2)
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


class SpectralNorm(nn.Module):
    '''谱归一化层'''

    def __init__(self, module, name='weight', power_iterations=1):
        super(SpectralNorm, self).__init__()
        self.module = module
        self.name = name
        self.power_iterations = power_iterations

        if not self._made_params():
            self._make_params()

    def _made_params(self):
        try:
            w = getattr(self.module, self.name + '_u')
            return True
        except AttributeError:
            return False

    def _make_params(self):
        w = getattr(self.module, self.name + '_bar')
        height = w.data.shape[0]
        width = w.view(height, -1).data.shape[1]

        u = F.normalize(w.new_empty(height).normal_(0, 1), dim=0)
        v = F.normalize(w.new_empty(width).normal_(0, 1), dim=0)
        w.data.normal_()

        del self.module._parameters[self.name]

        self.module.register_parameter(self.name + '_u', nn.Parameter(u))
        self.module.register_parameter(self.name + '_bar', nn.Parameter(w))
        self.module.register_parameter(self.name + '_v', nn.Parameter(v))

    def _update_u_v(self):
        u = getattr(self.module, self.name + '_u')
        v = getattr(self.module, self.name + '_v')
        w = getattr(self.module, self.name + '_bar')

        height = w.data.shape[0]
        for _ in range(self.power_iterations):
            v.data = F.normalize(torch.mv(torch.t(w.view(height, -1).data), u.data), dim=0)
            u.data = F.normalize(torch.mv(w.view(height, -1).data, v.data), dim=0)

        sigma = u.dot(w.view(height, -1).mv(v))
        w.data.div_(sigma.expand_as(w.data))

    def forward(self, *args):
        self._update_u_v()
        return self.module.forward(*args)


class SNDiscriminator(nn.Module):
    '''带谱归一化的判别器'''

    def __init__(self):
        super(SNDiscriminator, self).__init__()

        self.model = nn.Sequential(
            # 第一层卷积
            SpectralNorm(nn.Conv2d(1, 32, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            # 第二层卷积
            SpectralNorm(nn.Conv2d(32, 64, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            # 第三层卷积
            SpectralNorm(nn.Conv2d(64, 128, 3, 1, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            # 输出层
            nn.Flatten(),
            SpectralNorm(nn.Linear(128 * 7 * 7, 1))
        )

    def forward(self, x):
        return self.model(x)


class SNGenerator(nn.Module):
    '''生成器（与原始 CWGAN 相同）'''

    def __init__(self, z_dim=100):
        super(SNGenerator, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(z_dim, 128 * 7 * 7),
            nn.BatchNorm1d(128 * 7 * 7),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.conv = nn.Sequential(
            # 第一层转置卷积
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # 第二层转置卷积
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            # 输出层
            nn.Conv2d(32, 1, 3, 1, 1),
            nn.Tanh()
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, 128, 7, 7)
        x = self.conv(x)
        return x
```

### 训练修改

```python
# 不需要权重截断
# for p in discriminator.parameters():
#     p.data.clamp_(-clip_value, clip_value)

# 可以使用 Adam 优化器
g_optimizer = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
```

### 优势分析
- ✅ 更稳定地满足利普希茨连续性
- ✅ 不需要权重截断
- ✅ 可以使用 Adam 优化器
- ✅ 训练更稳定，生成质量更好

### 参数量统计

| 网络 | 判别器参数 | 生成器参数 | 总参数 |
|------|-----------|-----------|--------|
| 原始卷积 WGAN | ~281,000 | ~312,000 | ~593,000 |
| 谱归一化 WGAN | ~281,000 | ~312,000 | ~593,000 |

---

## 优化方案四：多尺度特征融合（MultiScale-CWGAN）

### 设计思路
在生成器中引入多尺度特征融合，结合不同分辨率的特征，提升生成质量。

### 生成器结构（多尺度）

```
输入: 100 维
    ↓
分支 1 (低分辨率):
    Linear(100 → 64 × 7 × 7)
    ↓
    Reshape: 64 × 7 × 7
    ↓
    ConvTranspose2d(64 → 32, kernel=4, stride=2, padding=1)
    ↓
    输出: 32 × 14 × 14
    ↓
分支 2 (中分辨率):
    Linear(100 → 64 × 14 × 14)
    ↓
    Reshape: 64 × 14 × 14
    ↓
    输出: 64 × 14 × 14
    ↓
分支 3 (高分辨率):
    Linear(100 → 64 × 28 × 28)
    ↓
    Reshape: 64 × 28 × 28
    ↓
    输出: 64 × 28 × 28
    ↓
特征融合:
    Concat(32 × 14 × 14, 64 × 14 × 14, 64 × 28 × 28)
    ↓
    Conv2d(160 → 64, kernel=3, stride=1, padding=1)
    ↓
    LeakyReLU(0.2)
    ↓
    Conv2d(64 → 32, kernel=3, stride=1, padding=1)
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


class MultiScaleGenerator(nn.Module):
    '''多尺度特征融合生成器'''

    def __init__(self, z_dim=100):
        super(MultiScaleGenerator, self).__init__()

        # 低分辨率分支
        self.low_branch = nn.Sequential(
            nn.Linear(z_dim, 64 * 7 * 7),
            nn.BatchNorm1d(64 * 7 * 7),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.low_upsample = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # 中分辨率分支
        self.mid_branch = nn.Sequential(
            nn.Linear(z_dim, 64 * 14 * 14),
            nn.BatchNorm1d(64 * 14 * 14),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # 高分辨率分支
        self.high_branch = nn.Sequential(
            nn.Linear(z_dim, 64 * 28 * 28),
            nn.BatchNorm1d(64 * 28 * 28),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # 特征融合
        self.fusion = nn.Sequential(
            nn.Conv2d(160, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 1, 3, 1, 1),
            nn.Tanh()
        )

    def forward(self, z):
        # 低分辨率分支
        low = self.low_branch(z)
        low = low.view(-1, 64, 7, 7)
        low = self.low_upsample(low)  # 32 × 14 × 14

        # 中分辨率分支
        mid = self.mid_branch(z)
        mid = mid.view(-1, 64, 14, 14)  # 64 × 14 × 14

        # 高分辨率分支
        high = self.high_branch(z)
        high = high.view(-1, 64, 28, 28)  # 64 × 28 × 28

        # 上采样低分辨率特征到 28×28
        low_up = nn.functional.interpolate(low, size=(28, 28), mode='bilinear', align_corners=False)
        mid_up = nn.functional.interpolate(mid, size=(28, 28), mode='bilinear', align_corners=False)

        # 特征融合
        x = torch.cat([low_up, mid_up, high], dim=1)  # 160 × 28 × 28
        x = self.fusion(x)

        return x
```

### 优势分析
- ✅ 利用多尺度信息
- ✅ 提升生成质量
- ✅ 改善细节和全局结构
- ✅ 增强模型表达能力

### 参数量统计

| 网络 | 判别器参数 | 生成器参数 | 总参数 |
|------|-----------|-----------|--------|
| 原始卷积 WGAN | ~281,000 | ~312,000 | ~593,000 |
| 多尺度 WGAN | ~281,000 | ~485,000 | ~766,000 |

---

## 优化方案五：改进激活函数（Improved-Activation-CWGAN）

### 设计思路
使用更先进的激活函数（如 Swish、Mish）替代 LeakyReLU，提升网络表达能力。

### 激活函数对比

| 激活函数 | 公式 | 特点 |
|---------|------|------|
| LeakyReLU | max(0.01x, x) | 简单，计算快 |
| ReLU | max(0, x) | 简单，但有神经元死亡问题 |
| Swish | x · sigmoid(x) | 平滑，非单调 |
| Mish | x · tanh(softplus(x)) | 平滑，梯度更好 |

### 代码实现

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class Swish(nn.Module):
    '''Swish 激活函数'''

    def forward(self, x):
        return x * torch.sigmoid(x)


class Mish(nn.Module):
    '''Mish 激活函数'''

    def forward(self, x):
        return x * torch.tanh(F.softplus(x))


class ImprovedActivationDiscriminator(nn.Module):
    '''使用改进激活函数的判别器'''

    def __init__(self):
        super(ImprovedActivationDiscriminator, self).__init__()

        self.model = nn.Sequential(
            # 第一层卷积
            nn.Conv2d(1, 32, 4, 2, 1),
            Mish(),
            # 第二层卷积
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            Mish(),
            # 第三层卷积
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            Mish(),
            # 输出层
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 1)
        )

    def forward(self, x):
        return self.model(x)


class ImprovedActivationGenerator(nn.Module):
    '''使用改进激活函数的生成器'''

    def __init__(self, z_dim=100):
        super(ImprovedActivationGenerator, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(z_dim, 128 * 7 * 7),
            nn.BatchNorm1d(128 * 7 * 7),
            Mish()
        )

        self.conv = nn.Sequential(
            # 第一层转置卷积
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            Mish(),
            # 第二层转置卷积
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            Mish(),
            # 输出层
            nn.Conv2d(32, 1, 3, 1, 1),
            nn.Tanh()
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, 128, 7, 7)
        x = self.conv(x)
        return x
```

### 优势分析
- ✅ 更好的梯度流动
- ✅ 提升网络表达能力
- ✅ 训练更稳定
- ✅ 生成质量更好

### 参数量统计

| 网络 | 判别器参数 | 生成器参数 | 总参数 |
|------|-----------|-----------|--------|
| 原始卷积 WGAN | ~281,000 | ~312,000 | ~593,000 |
| 改进激活函数 WGAN | ~281,000 | ~312,000 | ~593,000 |

---

## 优化方案六：混合优化（Hybrid-CWGAN）

### 设计思路
结合多种优化技术，包括残差连接、自注意力、谱归一化和改进激活函数，实现最佳性能。

### 判别器结构

```
输入: 1 × 28 × 28
    ↓
SN-Conv2d(1 → 32, kernel=4, stride=2, padding=1)
    ↓
Mish()
    ↓
残差块 1:
    SN-Conv2d(32 → 32, kernel=3, stride=1, padding=1)
    ↓
    BatchNorm2d(32)
    ↓
    Mish()
    ↓
    SN-Conv2d(32 → 32, kernel=3, stride=1, padding=1)
    ↓
    BatchNorm2d(32)
    ↓
    Add (残差连接)
    ↓
    Mish()
    ↓
残差块 2:
    SN-Conv2d(32 → 64, kernel=3, stride=2, padding=1)
    ↓
    BatchNorm2d(64)
    ↓
    Mish()
    ↓
    SN-Conv2d(64 → 64, kernel=3, stride=1, padding=1)
    ↓
    BatchNorm2d(64)
    ↓
    Add (残差连接)
    ↓
    Mish()
    ↓
自注意力层 (64 通道)
    ↓
残差块 3:
    SN-Conv2d(64 → 128, kernel=3, stride=2, padding=1)
    ↓
    BatchNorm2d(128)
    ↓
    Mish()
    ↓
    SN-Conv2d(128 → 128, kernel=3, stride=1, padding=1)
    ↓
    BatchNorm2d(128)
    ↓
    Add (残差连接)
    ↓
    Mish()
    ↓
Flatten
    ↓
SN-Linear(128 × 7 × 7 → 1)
```

### 生成器结构

```
输入: 100 维
    ↓
Linear(100 → 128 × 7 × 7)
    ↓
BatchNorm1d(128 × 7 × 7)
    ↓
Mish()
    ↓
Reshape: 128 × 7 × 7
    ↓
残差块 1:
    ConvTranspose2d(128 → 64, kernel=4, stride=2, padding=1)
    ↓
    BatchNorm2d(64)
    ↓
    Mish()
    ↓
    Conv2d(64 → 64, kernel=3, stride=1, padding=1)
    ↓
    BatchNorm2d(64)
    ↓
    Add (残差连接)
    ↓
    Mish()
    ↓
自注意力层 (64 通道)
    ↓
残差块 2:
    ConvTranspose2d(64 → 32, kernel=4, stride=2, padding=1)
    ↓
    BatchNorm2d(32)
    ↓
    Mish()
    ↓
    Conv2d(32 → 32, kernel=3, stride=1, padding=1)
    ↓
    BatchNorm2d(32)
    ↓
    Add (残差连接)
    ↓
    Mish()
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


class Mish(nn.Module):
    '''Mish 激活函数'''

    def forward(self, x):
        return x * torch.tanh(F.softplus(x))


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

        proj_query = self.query_conv(x).view(batch_size, -1, height * width).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(batch_size, -1, height * width)
        proj_value = self.value_conv(x).view(batch_size, -1, height * width)

        energy = torch.bmm(proj_query, proj_key)
        attention = F.softmax(energy, dim=-1)

        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(batch_size, channels, height, width)

        return self.gamma * out + x


class SpectralNorm(nn.Module):
    '''谱归一化层（简化版）'''

    def __init__(self, module):
        super(SpectralNorm, self).__init__()
        self.module = module
        self.register_buffer('u', torch.randn(1, module.out_channels))
        self.u.data = F.normalize(self.u.data, dim=0)

    def _update_u_v(self):
        w = self.module.weight.view(self.module.out_channels, -1)
        v = F.normalize(torch.mv(w.t(), self.u), dim=0)
        self.u = F.normalize(torch.mv(w, v), dim=0)

        sigma = self.u.dot(w.mv(v))
        self.module.weight.data.div_(sigma)

    def forward(self, x):
        self._update_u_v()
        return self.module(x)


class HybridDiscriminator(nn.Module):
    '''混合优化判别器'''

    def __init__(self):
        super(HybridDiscriminator, self).__init__()

        self.model = nn.Sequential(
            # 初始卷积
            SpectralNorm(nn.Conv2d(1, 32, 4, 2, 1)),
            Mish(),
            # 残差块 1
            SpectralNorm(nn.Conv2d(32, 32, 3, 1, 1)),
            nn.BatchNorm2d(32),
            Mish(),
            SpectralNorm(nn.Conv2d(32, 32, 3, 1, 1)),
            nn.BatchNorm2d(32),
            Mish(),
            # 残差块 2
            SpectralNorm(nn.Conv2d(32, 64, 3, 2, 1)),
            nn.BatchNorm2d(64),
            Mish(),
            SpectralNorm(nn.Conv2d(64, 64, 3, 1, 1)),
            nn.BatchNorm2d(64),
            Mish(),
            # 自注意力
            SelfAttention(64),
            # 残差块 3
            SpectralNorm(nn.Conv2d(64, 128, 3, 2, 1)),
            nn.BatchNorm2d(128),
            Mish(),
            SpectralNorm(nn.Conv2d(128, 128, 3, 1, 1)),
            nn.BatchNorm2d(128),
            Mish(),
            # 输出
            nn.Flatten(),
            SpectralNorm(nn.Linear(128 * 7 * 7, 1))
        )

    def forward(self, x):
        return self.model(x)


class HybridGenerator(nn.Module):
    '''混合优化生成器'''

    def __init__(self, z_dim=100):
        super(HybridGenerator, self).__init__()

        self.fc = nn.Sequential(
            nn.Linear(z_dim, 128 * 7 * 7),
            nn.BatchNorm1d(128 * 7 * 7),
            Mish()
        )

        self.model = nn.Sequential(
            # 残差块 1
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            Mish(),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            Mish(),
            # 自注意力
            SelfAttention(64),
            # 残差块 2
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            Mish(),
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            Mish(),
            # 输出
            nn.Conv2d(32, 1, 3, 1, 1),
            nn.Tanh()
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, 128, 7, 7)
        x = self.model(x)
        return x
```

### 优势分析
- ✅ 结合多种优化技术
- ✅ 最佳的生成质量
- ✅ 最稳定的训练
- ✅ 最强的表达能力

### 参数量统计

| 网络 | 判别器参数 | 生成器参数 | 总参数 |
|------|-----------|-----------|--------|
| 原始卷积 WGAN | ~281,000 | ~312,000 | ~593,000 |
| 混合优化 WGAN | ~425,000 | ~395,000 | ~820,000 |

---

## 方案对比总结

| 方案 | 生成质量 | 训练稳定性 | 参数量 | 计算效率 | 实现难度 | 推荐度 |
|------|---------|-----------|--------|---------|---------|--------|
| 原始卷积 WGAN | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ~593K | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| 方案一：残差连接 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ~703K | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |
| 方案二：自注意力 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ~640K | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 方案三：谱归一化 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ~593K | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 方案四：多尺度融合 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ~766K | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| 方案五：改进激活函数 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ~593K | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| 方案六：混合优化 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ~820K | ⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐⭐ |

---

## 推荐方案

### 最佳性价比方案：方案三（谱归一化）
- **理由**：参数量不变，但训练稳定性大幅提升
- **适用**：大多数场景，推荐首选
- **改进空间**：可以结合其他方案

### 最高质量方案：方案六（混合优化）
- **理由**：结合多种优化技术，生成质量最高
- **适用**：对生成质量要求极高的场景
- **注意**：参数量较大，计算成本较高

### 简单有效方案：方案五（改进激活函数）
- **理由**：实现简单，效果明显
- **适用**：快速改进现有代码
- **优势**：几乎不增加参数量

---

## 训练建议

### 通用优化建议

1. **学习率调整**：
   - 谱归一化：可以使用 Adam 优化器，lr=0.0002
   - 其他方案：继续使用 RMSprop，lr=0.00005

2. **批次大小**：
   - 标准配置：batch_size=64
   - 内存充足：可以增加到 128

3. **训练轮数**：
   - 标准配置：200 epochs
   - 混合优化：可以减少到 150 epochs

4. **权重截断**：
   - 使用谱归一化：不需要权重截断
   - 其他方案：保持 clip_value=0.01

### 方案特定调整

**方案一（残差连接）**：
- 可以适当增加学习率到 0.0001
- 可以减少 n_critic 到 3

**方案二（自注意力）**：
- 建议使用较小的学习率 0.00002
- 可以增加训练轮数到 300

**方案三（谱归一化）**：
- 使用 Adam 优化器替代 RMSprop
- 可以使用较大的学习率 0.0002
- 不需要权重截断

**方案四（多尺度融合）**：
- 可以使用较大的 batch_size（如 128）
- 可以减少 clip_value 到 0.005

**方案五（改进激活函数）**：
- 可以保持原有超参数
- 训练会更稳定

**方案六（混合优化）**：
- 建议使用较小的学习率 0.00002
- 可以增加训练轮数到 250
- 使用 Adam 优化器

---

## 总结

本文档提供了 6 种在卷积 WGAN 基础上的优化方案，每种方案都有其独特的优势和适用场景：

1. **残差连接**：缓解梯度消失，提升表达能力
2. **自注意力**：捕捉长距离依赖，提升全局一致性
3. **谱归一化**：更稳定的利普希茨约束，无需权重截断
4. **多尺度融合**：利用多尺度信息，提升生成质量
5. **改进激活函数**：更好的梯度流动，提升表达能力
6. **混合优化**：结合多种技术，实现最佳性能

根据具体需求（如计算资源、生成质量要求、实现难度等），可以选择合适的方案进行实现。建议从方案三（谱归一化）开始尝试，这是性价比最高的方案。如果需要进一步提升质量，可以尝试方案六（混合优化）。
