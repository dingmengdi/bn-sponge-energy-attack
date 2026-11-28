import torch
import torch.nn as nn
import torch.nn.functional as F

class Inception(nn.Module):
    def __init__(self, in_channels, n1x1, n3x3red, n3x3, n5x5red, n5x5, pool_proj):
        super(Inception, self).__init__()
        
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, n1x1, kernel_size=1),
            nn.BatchNorm2d(n1x1),
            nn.ReLU(inplace=True)
        )
        
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, n3x3red, kernel_size=1),
            nn.BatchNorm2d(n3x3red),
            nn.ReLU(inplace=True),
            nn.Conv2d(n3x3red, n3x3, kernel_size=3, padding=1),
            nn.BatchNorm2d(n3x3),
            nn.ReLU(inplace=True)
        )
        
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, n5x5red, kernel_size=1),
            nn.BatchNorm2d(n5x5red),
            nn.ReLU(inplace=True),
            nn.Conv2d(n5x5red, n5x5, kernel_size=5, padding=2),
            nn.BatchNorm2d(n5x5),
            nn.ReLU(inplace=True)
        )
        
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, pool_proj, kernel_size=1),
            nn.BatchNorm2d(pool_proj),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        branch4 = self.branch4(x)
        outputs = [branch1, branch2, branch3, branch4]
        return torch.cat(outputs, 1)

class GoogLeNet(nn.Module):
    def __init__(self, num_classes=10, input_size=32):
        super(GoogLeNet, self).__init__()
        
        self.input_size = input_size
        
        if input_size == 32:
            self.pre_layers = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True)
            )
        elif input_size == 64:
            self.pre_layers = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True)
            )
        elif input_size == 128:
            self.pre_layers = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            )
        else:
            self.pre_layers = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True)
        )
        
        self.maxpool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.inception3a = Inception(192, 64, 96, 128, 16, 32, 32)
        self.inception3b = Inception(256, 128, 128, 192, 32, 96, 64)
        
        self.maxpool2 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.inception4a = Inception(480, 192, 96, 208, 16, 48, 64)
        self.inception4b = Inception(512, 160, 112, 224, 24, 64, 64)
        self.inception4c = Inception(512, 128, 128, 256, 24, 64, 64)
        self.inception4d = Inception(512, 112, 144, 288, 32, 64, 64)
        self.inception4e = Inception(528, 256, 160, 320, 32, 128, 128)
        
        self.maxpool3 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.inception5a = Inception(832, 256, 160, 320, 32, 128, 128)
        self.inception5b = Inception(832, 384, 192, 384, 48, 128, 128)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(1024, num_classes)
    
    def forward(self, x):
        out = self.pre_layers(x)
        
        out = self.conv2(out)
        out = self.conv3(out)
        
        out = self.maxpool1(out)
        
        out = self.inception3a(out)
        out = self.inception3b(out)
        
        out = self.maxpool2(out)
        
        out = self.inception4a(out)
        out = self.inception4b(out)
        out = self.inception4c(out)
        out = self.inception4d(out)
        out = self.inception4e(out)
        
        out = self.maxpool3(out)
        
        out = self.inception5a(out)
        out = self.inception5b(out)
        
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.dropout(out)
        out = self.fc(out)
        
        return out

GoogLeNetCIFAR = GoogLeNet

def test():
    print("=" * 60)
    print("测试 GoogLeNet 模型")
    print("=" * 60)
    
    print("\n1. 小图像配置（32×32）")
    net = GoogLeNet(num_classes=10, input_size=32)
    x = torch.randn(2, 3, 32, 32)
    y = net(x)
    print(f"   输入形状: {x.shape}")
    print(f"   输出形状: {y.shape}")
    
    print("\n2. 大图像配置（224×224）")
    net_large = GoogLeNet(num_classes=1000, input_size=224)
    x_large = torch.randn(2, 3, 224, 224)
    y_large = net_large(x_large)
    print(f"   输入形状: {x_large.shape}")
    print(f"   输出形状: {y_large.shape}")
    
    print("\n3. 特征图尺寸变化（32×32 输入）：")
    print(f"   输入: {x.shape}")
    
    out = net.pre_layers(x)
    print(f"   pre_layers: {out.shape}")
    
    out = net.conv2(out)
    print(f"   conv2: {out.shape}")
    
    out = net.conv3(out)
    print(f"   conv3: {out.shape}")
    
    out = net.maxpool1(out)
    print(f"   maxpool1: {out.shape}")
    
    out = net.inception3a(out)
    print(f"   inception3a: {out.shape}")
    
    out = net.inception3b(out)
    print(f"   inception3b: {out.shape}")
    
    out = net.maxpool2(out)
    print(f"   maxpool2: {out.shape}")
    
    out = net.inception4a(out)
    print(f"   inception4a: {out.shape}")
    
    out = net.inception4e(out)
    print(f"   inception4e: {out.shape}")
    
    out = net.maxpool3(out)
    print(f"   maxpool3: {out.shape}")
    
    out = net.inception5b(out)
    print(f"   inception5b: {out.shape}")
    
    print("\n" + "=" * 60)
    print("测试通过！")
    print("=" * 60)

if __name__ == '__main__':
    test()
