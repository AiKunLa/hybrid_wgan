#coding:utf-8
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision.utils import save_image
import matplotlib.pyplot as plt
import numpy as np

import os


# 超参数
gpu_id = None
if gpu_id is not None:
	os.environ['CUDA_VISIBLE_DEVICES'] = gpu_id
	device = torch.device('cuda')
else:
	device = torch.device('cpu')
if os.path.exists('cwgan_images') is False:
	os.makedirs('cwgan_images')
z_dim = 100
batch_size = 64
learning_rate = 0.00005
total_epochs = 200
clip_value = 0.01
n_critic = 5


class ConvDiscriminator(nn.Module):
	'''卷积判别器，用于1x28x28的MNIST数据'''

	def __init__(self):
		super(ConvDiscriminator, self).__init__()

		self.model = nn.Sequential(
			# 第一层卷积: 28x28 -> 14x14
			nn.Conv2d(1, 32, 4, 2, 1),
			nn.LeakyReLU(0.2, inplace=True),
			# 第二层卷积: 14x14 -> 7x7
			nn.Conv2d(32, 64, 4, 2, 1),
			nn.BatchNorm2d(64),
			nn.LeakyReLU(0.2, inplace=True),
			# 第三层卷积: 7x7 -> 7x7
			nn.Conv2d(64, 128, 3, 1, 1),
			nn.BatchNorm2d(128),
			nn.LeakyReLU(0.2, inplace=True),
			# 输出层
			nn.Flatten(),
			nn.Linear(128 * 7 * 7, 1)
		)

	def forward(self, x):
		return self.model(x)


class ConvGenerator(nn.Module):
	'''卷积生成器，用于1x28x28的MNIST数据'''

	def __init__(self, z_dim=100):
		super(ConvGenerator, self).__init__()

		self.fc = nn.Sequential(
			nn.Linear(z_dim, 128 * 7 * 7),
			nn.BatchNorm1d(128 * 7 * 7),
			nn.LeakyReLU(0.2, inplace=True)
		)

		self.conv = nn.Sequential(
			# 第一层转置卷积: 7x7 -> 14x14
			nn.ConvTranspose2d(128, 64, 4, 2, 1),
			nn.BatchNorm2d(64),
			nn.LeakyReLU(0.2, inplace=True),
			# 第二层转置卷积: 14x14 -> 28x28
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


# 初始化构建判别器和生成器
discriminator = ConvDiscriminator().to(device)
generator = ConvGenerator(z_dim=z_dim).to(device)

# 初始化优化器，使用RMSprop优化器
g_optimizer = torch.optim.RMSprop(generator.parameters(), lr=learning_rate)
d_optimizer = torch.optim.RMSprop(discriminator.parameters(), lr=learning_rate)

# 加载MNIST数据集
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
dataset = torchvision.datasets.MNIST(root='data/', train=True, transform=transform, download=True)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

# 随机产生100个向量，用于生成效果图
fixed_z = torch.randn([100, z_dim]).to(device)

# 记录训练损失
d_losses = []
g_losses = []
d_losses_mean = []
g_losses_mean = []
epoch_d_losses = []
epoch_g_losses = []


def plot_training_curves():
    """绘制训练损失曲线和训练稳定性图"""
    plt.figure(figsize=(15, 10))
    
    # 子图1: 损失曲线
    plt.subplot(2, 2, 1)
    plt.plot(d_losses, label='D Loss', alpha=0.6, linewidth=0.5)
    plt.plot(g_losses, label='G Loss', alpha=0.6, linewidth=0.5)
    plt.plot(d_losses_mean, label='D Loss (Mean)', linewidth=2, color='red')
    plt.plot(g_losses_mean, label='G Loss (Mean)', linewidth=2, color='blue')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title('Training Loss Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图2: 每轮平均损失
    plt.subplot(2, 2, 2)
    plt.plot(epoch_d_losses, label='D Loss per Epoch', marker='o', linewidth=2)
    plt.plot(epoch_g_losses, label='G Loss per Epoch', marker='s', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Average Loss per Epoch')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图3: 判别器损失稳定性（滑动窗口标准差）
    plt.subplot(2, 2, 3)
    window_size = 100
    if len(d_losses) > window_size:
        d_loss_std = []
        for i in range(len(d_losses) - window_size + 1):
            d_loss_std.append(np.std(d_losses[i:i + window_size]))
        plt.plot(d_loss_std, label='D Loss Std (window=100)', linewidth=2)
        plt.xlabel('Iteration')
        plt.ylabel('Standard Deviation')
        plt.title('Discriminator Loss Stability')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    # 子图4: 生成器损失稳定性（滑动窗口标准差）
    plt.subplot(2, 2, 4)
    if len(g_losses) > window_size:
        g_loss_std = []
        for i in range(len(g_losses) - window_size + 1):
            g_loss_std.append(np.std(g_losses[i:i + window_size]))
        plt.plot(g_loss_std, label='G Loss Std (window=100)', linewidth=2)
        plt.xlabel('Iteration')
        plt.ylabel('Standard Deviation')
        plt.title('Generator Loss Stability')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('cwgan_images/training_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("训练曲线和稳定性图已保存到 cwgan_images/training_curves.png")


def plot_loss_distribution():
    """绘制损失分布图"""
    plt.figure(figsize=(12, 4))
    
    # 子图1: 判别器损失分布
    plt.subplot(1, 2, 1)
    plt.hist(d_losses, bins=50, alpha=0.7, color='red', edgecolor='black')
    plt.xlabel('D Loss')
    plt.ylabel('Frequency')
    plt.title('Discriminator Loss Distribution')
    plt.grid(True, alpha=0.3)
    
    # 子图2: 生成器损失分布
    plt.subplot(1, 2, 2)
    plt.hist(g_losses, bins=50, alpha=0.7, color='blue', edgecolor='black')
    plt.xlabel('G Loss')
    plt.ylabel('Frequency')
    plt.title('Generator Loss Distribution')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('cwgan_images/loss_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("损失分布图已保存到 cwgan_images/loss_distribution.png")


# 开始训练，一共训练total_epochs
for epoch in range(total_epochs):

	# 在训练阶段，把生成器设置为训练模式；对应于后面的，在测试阶段，把生成器设置为测试模式
	generator = generator.train()
	
	# 记录当前epoch的损失
	epoch_d_loss_sum = 0
	epoch_g_loss_sum = 0
	epoch_g_count = 0

	# 训练一个epoch
	for i, data in enumerate(dataloader):

		# 加载真实数据，不加载标签
		real_images, _ = data
		real_images = real_images.to(device)

		# 从正态分布中采样batch_size个噪声，然后生成对应的图片
		z = torch.randn([batch_size, z_dim]).to(device)
		fake_images = generator(z)

		# 计算判别器损失，并优化判别器
		d_loss = - torch.mean(discriminator(real_images)) + torch.mean(discriminator(fake_images.detach()))
		d_optimizer.zero_grad()
		d_loss.backward()
		d_optimizer.step()

		# 为了保证利普斯次系数小于一个常数，进行权重截断
		for p in discriminator.parameters():
			p.data.clamp_(-clip_value, clip_value)

		# 每优化n_critic次判别器， 优化一次生成器
		if i % n_critic == 0:
			g_loss = - torch.mean(discriminator(fake_images))
			g_optimizer.zero_grad()
			g_loss.backward()
			g_optimizer.step()

			# 记录损失
			d_losses.append(d_loss.item())
			g_losses.append(g_loss.item())
			epoch_d_loss_sum += d_loss.item()
			epoch_g_loss_sum += g_loss.item()
			epoch_g_count += 1
			
			# 计算并记录平均损失
			d_losses_mean.append(np.mean(d_losses))
			g_losses_mean.append(np.mean(g_losses))

			# 输出损失
			print ("[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f]" % (epoch, total_epochs, i, len(dataloader), d_loss.item(), g_loss.item()))

	# 计算并记录每轮平均损失
	epoch_d_losses.append(epoch_d_loss_sum / len(dataloader))
	epoch_g_losses.append(epoch_g_loss_sum / epoch_g_count if epoch_g_count > 0 else 0)

	# 每训练一个epoch，把生成器设置为测试模型，生成效果图并保存
	generator = generator.eval()
	fixed_fake_images = generator(fixed_z)
	save_image(fixed_fake_images, 'cwgan_images/{}.png'.format(epoch), nrow=10, normalize=True)
	
	# 每10个epoch保存一次训练曲线
	if epoch % 10 == 0:
		plot_training_curves()

# 训练结束后，绘制最终的训练曲线和损失分布图
plot_training_curves()
plot_loss_distribution()

print("训练完成！")
