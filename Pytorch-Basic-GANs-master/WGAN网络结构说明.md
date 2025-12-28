# WGAN 网络结构说明文档

## 概述

WGAN（Wasserstein GAN）是一种改进的生成对抗网络，通过使用 Wasserstein 距离替代原始 GAN 中的 JS 散度，解决了训练不稳定和梯度消失的问题。

### 核心特点
- 使用 Wasserstein 距离作为损失函数
- 判别器输出层不使用 Sigmoid 激活函数
- 使用权重截断（Weight Clipping）保证利普希茨连续性
- 使用 RMSprop 优化器
- 判别器训练次数多于生成器

---

## 网络结构

### 1. 判别器（Discriminator）

判别器是一个全连接神经网络，用于判断输入图像是真实图像还是生成图像。

#### 网络架构

```
输入层: 28 × 28 = 784 维（MNIST 图像展平）
    ↓
全连接层: 784 → 512
    ↓
LeakyReLU(0.2)
    ↓
全连接层: 512 → 256
    ↓
LeakyReLU(0.2)
    ↓
输出层: 256 → 1（实数值，不使用 Sigmoid）
```

#### 代码实现

```python
class Discriminator(nn.Module):
    '''全连接判别器，用于1x28x28的MNIST数据'''

    def __init__(self):
        super(Discriminator, self).__init__()

        layers = []
        # 第一层
        layers.append(nn.Linear(in_features=28*28, out_features=512, bias=True))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        # 第二层
        layers.append(nn.Linear(in_features=512, out_features=256, bias=True))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        # 输出层：相比gan，不需要sigmoid
        layers.append(nn.Linear(in_features=256, out_features=1, bias=True))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        validity = self.model(x)
        return validity
```

#### 关键特性
- **输入维度**: 784（28×28 图像展平）
- **输出**: 实数值（非概率），表示样本的 Wasserstein 距离估计
- **激活函数**: 使用 LeakyReLU(0.2)，避免梯度消失
- **权重约束**: 训练时对权重进行截断，限制在 [-0.01, 0.01] 范围内

---

### 2. 生成器（Generator）

生成器是一个全连接神经网络，用于从随机噪声向量生成 MNIST 手写数字图像。

#### 网络架构

```
输入层: 100 维（随机噪声向量 z）
    ↓
全连接层: 100 → 128
    ↓
LeakyReLU(0.2)
    ↓
全连接层: 128 → 256
    ↓
BatchNorm1d(256, momentum=0.8)
    ↓
LeakyReLU(0.2)
    ↓
全连接层: 256 → 512
    ↓
BatchNorm1d(512, momentum=0.8)
    ↓
LeakyReLU(0.2)
    ↓
输出层: 512 → 784
    ↓
Tanh
    ↓
重塑: 784 → 1 × 28 × 28
```

#### 代码实现

```python
class Generator(nn.Module):
    '''全连接生成器，用于1x28x28的MNIST数据'''

    def __init__(self, z_dim):
        super(Generator, self).__init__()

        layers= []

        # 第一层
        layers.append(nn.Linear(in_features=z_dim, out_features=128))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        # 第二层
        layers.append(nn.Linear(in_features=128, out_features=256))
        layers.append(nn.BatchNorm1d(256, 0.8))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        # 第三层
        layers.append(nn.Linear(in_features=256, out_features=512))
        layers.append(nn.BatchNorm1d(512, 0.8))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        # 输出层
        layers.append(nn.Linear(in_features=512, out_features=28*28))
        layers.append(nn.Tanh())

        self.model = nn.Sequential(*layers)

    def forward(self, z):
        x = self.model(z)
        x = x.view(-1, 1, 28, 28)
        return x
```

#### 关键特性
- **输入维度**: 100 维随机噪声向量（从标准正态分布采样）
- **输出维度**: 1 × 28 × 28 灰度图像
- **归一化**: 使用 BatchNorm1d 稳定训练
- **激活函数**: 隐藏层使用 LeakyReLU(0.2)，输出层使用 Tanh
- **输出范围**: Tanh 将输出限制在 [-1, 1]，与数据预处理匹配

---

## 训练过程

### 损失函数

WGAN 使用 Wasserstein 距离的近似作为损失函数：

#### 判别器损失
```python
d_loss = - torch.mean(discriminator(real_images)) + torch.mean(discriminator(fake_images.detach()))
```

- 最大化真实图像的判别器输出
- 最小化生成图像的判别器输出
- 目标：最大化 Wasserstein 距离估计

#### 生成器损失
```python
g_loss = - torch.mean(discriminator(fake_images))
```

- 最小化生成图像的判别器输出
- 目标：最小化 Wasserstein 距离估计

### 训练步骤

1. **数据准备**
   - 从 MNIST 数据集加载真实图像
   - 从标准正态分布采样噪声向量 z

2. **判别器训练**（每个 batch 训练 1 次）
   - 计算判别器损失
   - 反向传播更新判别器参数
   - 对判别器权重进行截断：`p.data.clamp_(-clip_value, clip_value)`

3. **生成器训练**（每 n_critic=5 个 batch 训练 1 次）
   - 计算生成器损失
   - 反向传播更新生成器参数

4. **图像生成**
   - 每个 epoch 结束后，使用固定的噪声向量生成图像
   - 保存生成图像用于可视化训练进度

### 优化器配置

```python
g_optimizer = torch.optim.RMSprop(generator.parameters(), lr=learning_rate)
d_optimizer = torch.optim.RMSprop(discriminator.parameters(), lr=learning_rate)
```

- 使用 RMSprop 优化器（而非 Adam）
- 学习率：0.00005（比标准 GAN 更小）

---

## 关键技术点

### 1. 权重截断（Weight Clipping）

为了满足利普希茨连续性约束，对判别器的权重进行截断：

```python
for p in discriminator.parameters():
    p.data.clamp_(-clip_value, clip_value)
```

- **clip_value**: 0.01
- **作用**: 限制判别器的梯度，保证训练稳定
- **缺点**: 可能导致梯度消失或网络容量受限

### 2. 不使用 Sigmoid

判别器输出层不使用 Sigmoid 激活函数，直接输出实数值：

```python
layers.append(nn.Linear(in_features=256, out_features=1, bias=True))
# 没有 Sigmoid
```

- **优势**: 提供有意义的梯度信号，避免梯度消失
- **输出含义**: Wasserstein 距离估计值，而非概率

### 3. 不平衡的训练频率

判别器训练次数多于生成器：

```python
n_critic = 5  # 每训练 5 次判别器，训练 1 次生成器

if i % n_critic == 0:
    # 训练生成器
```

- **原因**: 判别器需要更充分地学习 Wasserstein 距离
- **优势**: 提高训练稳定性

---

## 超参数配置

| 参数 | 值 | 说明 |
|------|-----|------|
| `z_dim` | 100 | 噪声向量维度 |
| `batch_size` | 64 | 批次大小 |
| `learning_rate` | 0.00005 | 学习率（RMSprop） |
| `total_epochs` | 200 | 总训练轮数 |
| `clip_value` | 0.01 | 权重截断阈值 |
| `n_critic` | 5 | 判别器训练次数与生成器训练次数的比值 |

---

## 数据预处理

```python
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
```

- 将图像转换为张量
- 归一化到 [-1, 1] 范围，与生成器输出的 Tanh 激活函数匹配

---

## 网络参数统计

### 判别器参数量

| 层 | 输入维度 | 输出维度 | 权重参数 | 偏置参数 |
|---|---------|---------|---------|---------|
| FC1 | 784 | 512 | 401,408 | 512 |
| FC2 | 512 | 256 | 131,072 | 256 |
| FC3 | 256 | 1 | 256 | 1 |
| **总计** | - | - | **532,736** | **769** |

### 生成器参数量

| 层 | 输入维度 | 输出维度 | 权重参数 | 偏置参数 |
|---|---------|---------|---------|---------|
| FC1 | 100 | 128 | 12,800 | 128 |
| FC2 | 128 | 256 | 32,768 | 256 |
| FC3 | 256 | 512 | 131,072 | 512 |
| FC4 | 512 | 784 | 401,408 | 784 |
| **总计** | - | - | **578,048** | **1,680** |

---

## 与原始 GAN 的对比

| 特性 | 原始 GAN | WGAN |
|------|---------|------|
| 损失函数 | JS 散度 | Wasserstein 距离 |
| 判别器输出 | 概率（Sigmoid） | 实数值（无 Sigmoid） |
| 优化器 | Adam | RMSprop |
| 权重约束 | 无 | 权重截断 |
| 训练稳定性 | 较差 | 较好 |
| 梯度消失 | 容易出现 | 很少出现 |
| 损失意义 | 无明确意义 | 反映训练进度 |

---

## 训练输出

每个 batch 输出训练损失：

```
[Epoch 0/200] [Batch 0/937] [D loss: -0.123456] [G loss: -0.234567]
```

- **D loss**: 判别器损失（负值表示 Wasserstein 距离）
- **G loss**: 生成器损失（负值）
- 损失值越小，表示训练效果越好

---

## 生成图像

每个 epoch 结束后生成 100 张图像（10×10 网格）：

```python
fixed_z = torch.randn([100, z_dim]).to(device)
fixed_fake_images = generator(fixed_z)
save_image(fixed_fake_images, 'wgan_images/{}.png'.format(epoch), nrow=10, normalize=True)
```

- 使用固定的噪声向量，便于观察训练进度
- 图像保存在 `wgan_images/` 目录
- 文件名格式：`{epoch}.png`

---

## 总结

WGAN 通过以下改进解决了原始 GAN 的训练问题：

1. **使用 Wasserstein 距离**：提供有意义的梯度信号
2. **移除 Sigmoid**：避免梯度消失
3. **权重截断**：保证利普希茨连续性
4. **RMSprop 优化器**：更稳定的训练
5. **不平衡训练频率**：判别器训练更充分

这些改进使得 WGAN 训练更稳定，生成质量更好，并且损失值能够反映真实的训练进度。
