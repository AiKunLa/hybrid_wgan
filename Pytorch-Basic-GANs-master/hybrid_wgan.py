#coding:utf-8
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision.utils import save_image

import os


# 超参数
gpu_id = None
if gpu_id is not None:
	os.environ['CUDA_VISIBLE_DEVICES'] = gpu_id
	device = torch.device('cuda')
else:
	device = torch.device('cpu')
if os.path.exists('hybrid_wgan_images') is False:
	os.makedirs('hybrid_wgan_images')
z_dim = 100
batch_size = 64
learning_rate = 0.00002
total_epochs = 200
clip_value = 0.01
n_critic = 5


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


class ResidualBlock(nn.Module):
	'''残差块'''

	def __init__(self, in_channels, out_channels, stride=1, downsample=False):
		super(ResidualBlock, self).__init__()

		self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1)
		self.bn1 = nn.BatchNorm2d(out_channels)
		self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
		self.bn2 = nn.BatchNorm2d(out_channels)
		self.downsample = downsample
		self.mish = Mish()

		if downsample:
			self.shortcut = nn.Conv2d(in_channels, out_channels, 1, stride, 0)

	def forward(self, x):
		residual = x

		out = self.conv1(x)
		out = self.bn1(out)
		out = self.mish(out)

		out = self.conv2(out)
		out = self.bn2(out)

		if self.downsample:
			residual = self.shortcut(x)

		out += residual
		out = self.mish(out)

		return out


class HybridDiscriminator(nn.Module):
	'''混合优化判别器'''

	def __init__(self):
		super(HybridDiscriminator, self).__init__()

		self.mish = Mish()

		self.model = nn.Sequential(
			# 初始卷积: 28x28 -> 14x14
			nn.Conv2d(1, 32, 4, 2, 1),
			self.mish,
			# 残差块 1: 14x14 -> 14x14
			ResidualBlock(32, 32, stride=1, downsample=False),
			# 残差块 2: 14x14 -> 7x7
			ResidualBlock(32, 64, stride=2, downsample=True),
			# 自注意力: 7x7
			SelfAttention(64),
			# 残差块 3: 7x7 -> 4x4
			ResidualBlock(64, 128, stride=2, downsample=True),
			# 输出
			nn.Flatten(),
			nn.Linear(128 * 4 * 4, 1)
		)

	def forward(self, x):
		return self.model(x)


class HybridGenerator(nn.Module):
	'''混合优化生成器'''

	def __init__(self, z_dim=100):
		super(HybridGenerator, self).__init__()

		self.mish = Mish()

		self.fc = nn.Sequential(
			nn.Linear(z_dim, 128 * 7 * 7),
			nn.BatchNorm1d(128 * 7 * 7),
			self.mish
		)

		self.model = nn.Sequential(
			# 残差块 1
			nn.ConvTranspose2d(128, 64, 4, 2, 1),
			nn.BatchNorm2d(64),
			self.mish,
			nn.Conv2d(64, 64, 3, 1, 1),
			nn.BatchNorm2d(64),
			self.mish,
			# 自注意力
			SelfAttention(64),
			# 残差块 2
			nn.ConvTranspose2d(64, 32, 4, 2, 1),
			nn.BatchNorm2d(32),
			self.mish,
			nn.Conv2d(32, 32, 3, 1, 1),
			nn.BatchNorm2d(32),
			self.mish,
			# 输出
			nn.Conv2d(32, 1, 3, 1, 1),
			nn.Tanh()
		)

	def forward(self, z):
		x = self.fc(z)
		x = x.view(-1, 128, 7, 7)
		x = self.model(x)
		return x


# 初始化构建判别器和生成器
discriminator = HybridDiscriminator().to(device)
generator = HybridGenerator(z_dim=z_dim).to(device)

# 初始化优化器，使用RMSprop优化器
g_optimizer = torch.optim.RMSprop(generator.parameters(), lr=learning_rate)
d_optimizer = torch.optim.RMSprop(discriminator.parameters(), lr=learning_rate)

# 加载MNIST数据集
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
dataset = torchvision.datasets.MNIST(root='data/', train=True, transform=transform, download=True)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

# 随机产生100个向量，用于生成效果图
fixed_z = torch.randn([100, z_dim]).to(device)

# 开始训练，一共训练total_epochs
for epoch in range(total_epochs):

	# 在训练阶段，把生成器设置为训练模式；对应于后面的，在测试阶段，把生成器设置为测试模式
	generator = generator.train()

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

			# 输出损失
			print ("[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f]" % (epoch, total_epochs, i, len(dataloader), d_loss.item(), g_loss.item()))

	# 每训练一个epoch，把生成器设置为测试模型，生成效果图并保存
	generator = generator.eval()
	fixed_fake_images = generator(fixed_z)
	save_image(fixed_fake_images, 'hybrid_wgan_images/{}.png'.format(epoch), nrow=10, normalize=True)
