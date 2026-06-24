#SRCNN

import math
from torch import nn
import torch
import torch.nn.functional as F

class SRCNN(nn.Module):
    def __init__(self, num_channels=3):
        super(SRCNN, self).__init__()
        self.conv1 = nn.Conv2d(num_channels, 64, kernel_size=9, padding=9 // 2)
        self.conv2 = nn.Conv2d(64, 32, kernel_size=5, padding=5 // 2)
        self.conv3 = nn.Conv2d(32, num_channels, kernel_size=5, padding=5 // 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.conv3(x)
        return x
    
class SRCNN_4x(nn.Module):
    def __init__(self, num_channels=3, upscale_factor=4):
        super(SRCNN_4x, self).__init__()
        # 特征提取层（与原SRCNN一致）
        self.conv1 = nn.Conv2d(num_channels, 64, kernel_size=9, padding=9//2)
        self.conv2 = nn.Conv2d(64, 32, kernel_size=5, padding=5//2)
        # 上采样准备：将通道数扩展为 num_channels * (upscale_factor^2)
        self.conv3 = nn.Conv2d(32, num_channels * (upscale_factor ** 2), 
                               kernel_size=5, padding=5//2)
        # PixelShuffle 将通道像素重新排列为空间像素，实现 H,W 各放大 upscale_factor 倍
        self.pixel_shuffle = nn.PixelShuffle(upscale_factor)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.conv3(x)                # 输出通道数 = 3 * 16 = 48
        x = self.pixel_shuffle(x)        # (N, 48, H, W) → (N, 3, 4H, 4W)
        return x