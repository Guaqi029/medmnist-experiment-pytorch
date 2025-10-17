"""
Adapted from kuangliu/pytorch-cifar.
ResNet model definitions for MedMNIST dataset
"""

import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """Basic Block: Residual block with two 3x3 convolutional layers
    
    Used in shallower ResNet networks (e.g., ResNet18, ResNet34)
    expansion defines the output channel expansion ratio
    """
    """基础块：包含两个 3x3 卷积层的残差块
    用于较浅的 ResNet 网络（例如 ResNet18、ResNet34）
    expansion 定义输出通道的扩展比例
    """
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        """Initialize Basic Block
        
        Args:
            in_planes (int): Number of input channels 输入通道数
            planes (int): Number of output channels 输出通道数
            stride (int): Convolution stride, default is 1 卷积步幅，默认为 1
        """
        super(BasicBlock, self).__init__()
        # First convolution: 3x3 conv, possible downsampling 可能向下采样
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False) #将b设置F因为归一化层中有bn.bias，所以不需要偏置,y = γ * (x - μ) / √(σ² + ε) + β
        self.bn1 = nn.BatchNorm2d(planes)
        
        # Second convolution: 3x3 conv, maintain feature map size 保持特征图大小
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        # Shortcut connection: use 1x1 conv when dimensions don't match 维度不匹配时使用 1x1 卷积
        # shortcut直连，如果输入输出维度不匹配，则用1x1卷积调整
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        """Forward pass
        
        Args:
            x: Input feature map
            
        Returns:
            Output feature map
        """
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)  # Residual connection
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    """Bottleneck Block: Residual block with 1x1 -> 3x3 -> 1x1 conv layers
    
    Used in deeper ResNet networks (e.g., ResNet50, ResNet101)
    First reduce dimensions with 1x1 conv, then extract features with 3x3 conv,
    finally restore dimensions with 1x1 conv
    """
    """瓶颈块：包含 1x1 -> 3x3 -> 1x1 卷积层的残差块
    
    用于较深的 ResNet 网络（例如 ResNet50、ResNet101）
    首先使用 1x1 卷积降维，然后使用 3x3 卷积提取特征，
    最后使用 1x1 卷积恢复维度
    """
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        """Initialize Bottleneck Block
        
        Args:
            in_planes (int): Number of input channels
            planes (int): Number of intermediate channels (output is expansion*planes)
            stride (int): Convolution stride, default is 1
        """
        super(Bottleneck, self).__init__()
        # First 1x1 conv: dimensionality reduction
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        # 3x3 conv: feature extraction
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        # Last 1x1 conv: dimensionality restoration
        self.conv3 = nn.Conv2d(planes, self.expansion *
                               planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion*planes)

        # Shortcut connection: use 1x1 conv when dimensions don't match
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        """Forward pass
        
        Args:
            x: Input feature map
            
        Returns:
            Output feature map
        """
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)  # Residual connection
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    """Main ResNet class
    
    Supports different ResNet variants, adapted for single-channel input
    (suitable for grayscale medical images)
    """
    def __init__(self, block, num_blocks, in_channels=1, num_classes=2):
        """Initialize ResNet network
        
        Args:
            block: Residual block type (BasicBlock or Bottleneck)
            num_blocks (list): Number of blocks in each layer
            in_channels (int): Input channels, default is 1 (grayscale)
            num_classes (int): Number of classification classes, default is 2
        """
        super(ResNet, self).__init__()
        self.in_planes = 64

        # Initial conv layer: 7x7 conv replaced with 3x3 for small images
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        
        # Four residual layers
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        
        # Adaptive average pooling and fully connected layer
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)) # 将最后宽高变为1x1，形成全局概括池化
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        """Build residual layer
        
        Args:
            block: Residual block type
            planes (int): Number of output channels
            num_blocks (int): Number of residual blocks
            stride (int): Stride of the first block
            
        Returns:
            nn.Sequential: Residual layer sequence
        """

        """构建残差层
        参数:
        block: 残差块类型
        planes (int): 输出通道数
        num_blocks (int): 残差块数量
        stride (int): 第一个块的步幅
        返回:
        nn.Sequential: 残差层序列
        """
        # First block may downsample, subsequent blocks maintain size
        strides = [stride] + [1]*(num_blocks-1) #创建一个strides列表，列表长度与num_blocks相同，第一个元素为stride，其他元素为1
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        """Forward pass
        
        Args:
            x: Input image tensor
            
        Returns:
            Classification prediction
        """
        # Initial convolution and batch normalization
        out = F.relu(self.bn1(self.conv1(x)))
        
        # Four residual layers
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        
        # Global average pooling and classification
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)  # Flatten
        out = self.linear(out)
        return out


def ResNet18(in_channels, num_classes):
    """Build ResNet-18 model
    
    Args:
        in_channels: Number of input channels
        num_classes: Number of classification classes
        
    Returns:
        ResNet-18 model instance
    """
    return ResNet(BasicBlock, [2, 2, 2, 2], in_channels=in_channels, num_classes=num_classes)


def ResNet50(in_channels, num_classes):
    """Build ResNet-50 model
    
    Args:
        in_channels: Number of input channels
        num_classes: Number of classification classes
        
    Returns:
        ResNet-50 model instance
    """
    return ResNet(Bottleneck, [3, 4, 6, 3], in_channels=in_channels, num_classes=num_classes)
