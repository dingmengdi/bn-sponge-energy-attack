import torch
import torchvision
from torchvision.models.resnet import BasicBlock, Bottleneck
from collections import OrderedDict

from ..data.augment import Normalizer
from .vgg import VGG
from .googlenet import GoogLeNet
from .densenet import DenseNetCIFAR

class TransformNet(torch.nn.Module):

    def __init__(self, dnn, dnn_name, dataset_name):
        super(TransformNet, self).__init__()

        self.dnn_name = dnn_name
        self.normalizer = Normalizer(dataset_name)
        ft, classifier = self._split(dnn)

        self.dnn = torch.nn.Sequential(OrderedDict([
            ('transform', torch.nn.Sequential(self.normalizer)),
            ('features', torch.nn.Sequential(*ft)),
            ('classifier', torch.nn.Sequential(*classifier))
        ]))

    def forward(self, x):
        z = self.dnn(x)
        return z

    def _split(self, dnn):
        layer_cake = list(dnn.children())
        last_layer = torch.nn.Sequential(*layer_cake[-1:])
        head_model = torch.nn.Sequential(*layer_cake[:-1])

        classifier = [last_layer, torch.nn.Flatten(1)]
        ft = [head_model] if 'squeezenet' in self.dnn_name else [head_model, torch.nn.Flatten(1)]
        return ft, classifier

def get_model(model_name, dataset_name, pretrained=False):
    if pretrained:
        raise ValueError('重构版不支持 pretrained 路径（主实验均为 from-scratch）。')

    if 'CIFAR' in dataset_name or 'MNIST' in dataset_name:
        in_channels = 1 if dataset_name == 'MNIST' else 3
        num_classes = 10 if dataset_name in ['CIFAR10', 'MNIST'] else 100

        if 'resnet' in model_name.lower():
            model = resnet_picker(model_name, dataset_name)
        elif 'vgg' in model_name.lower():
            vgg_name = model_name.upper()
            if vgg_name == 'VGG':
                vgg_name = 'VGG16'
            model = VGG(vgg_name, in_channels=in_channels, num_classes=num_classes)
        elif model_name.lower() == 'googlenet':
            model = GoogLeNet(num_classes=num_classes, input_size=32)
        elif 'densenet' in model_name.lower():
            model = DenseNetCIFAR(num_classes=num_classes)
        else:
            raise ValueError(f'数据集 {dataset_name} 未实现架构 {model_name}。')

    elif 'GTSRB' in dataset_name:
        num_classes = 43

        if 'vgg' in model_name.lower():
            model = VGG('VGG16', num_classes=num_classes)
        elif 'resnet' in model_name.lower():
            model = resnet_picker(model_name, dataset_name)
        elif model_name.lower() == 'googlenet':
            model = GoogLeNet(num_classes=num_classes, input_size=32)
        elif 'densenet' in model_name.lower():
            model = DenseNetCIFAR(num_classes=num_classes)
        else:
            raise ValueError(f'GTSRB 未实现模型 {model_name}')
    elif dataset_name == 'Food101':
        if 'resnet' in model_name.lower():
            model = resnet_picker(model_name, dataset_name)
        else:
            raise ValueError(f'Food101 未实现模型 {model_name}（已移植：resnet18）')
    else:
        raise ValueError(f'未实现数据集 {dataset_name}（主实验口径：CIFAR10/GTSRB/Food101）。')

    model = TransformNet(model, model_name, dataset_name)
    return model

def resnet_picker(arch, dataset):
    in_channels = 1 if dataset == 'MNIST' else 3
    num_classes = 10

    if dataset in ['CIFAR10', 'MNIST']:
        num_classes = 10
        initial_conv = [3, 1, 1]
    elif dataset in ['GTSRB']:
        num_classes = 43
        initial_conv = [3, 1, 1]
    elif dataset in ['CelebA', 'CelebAL']:
        num_classes = 8
        initial_conv = [7, 2, 3]
    elif dataset == 'CIFAR100':
        num_classes = 100
        initial_conv = [3, 1, 1]
    elif dataset == 'TinyImageNet':
        num_classes = 200
        initial_conv = [7, 2, 3]
    elif dataset == 'Food101':
        num_classes = 101
        initial_conv = [7, 2, 3]
    else:
        raise ValueError(f'ResNet 未知数据集 {dataset}。')

    if arch == 'resnet18':
        return ResNet(torchvision.models.resnet.BasicBlock, [2, 2, 2, 2], num_classes=num_classes, base_width=64,
                      initial_conv=initial_conv)
    elif arch == 'resnet34':
        return ResNet(torchvision.models.resnet.BasicBlock, [3, 4, 6, 3], num_classes=num_classes, base_width=64,
                      initial_conv=initial_conv)
    elif arch == 'resnet50':
        return ResNet(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3], num_classes=num_classes, base_width=64,
                      initial_conv=initial_conv)
    elif arch == 'resnet101':
        return ResNet(torchvision.models.resnet.Bottleneck, [3, 4, 23, 3], num_classes=num_classes, base_width=64,
                      initial_conv=initial_conv)
    elif arch == 'resnet152':
        return ResNet(torchvision.models.resnet.Bottleneck, [3, 8, 36, 3], num_classes=num_classes, base_width=64,
                      initial_conv=initial_conv)
    else:
        raise ValueError(f'无效的 ResNet [{dataset}] 模型选择: {arch}。')

class ResNet(torchvision.models.ResNet):

    def __init__(self, block, layers, num_classes=10, zero_init_residual=False,
                 groups=1, base_width=64, replace_stride_with_dilation=[False, False, False, False],
                 norm_layer=torch.nn.BatchNorm2d, strides=[1, 2, 2, 2], initial_conv=[3, 1, 1]):
        super(torchvision.models.ResNet, self).__init__()
        self._norm_layer = norm_layer

        self.dilation = 1
        if len(replace_stride_with_dilation) != 4:
            raise ValueError("replace_stride_with_dilation 参数必须是 None 或包含4个元素的元组，"
                             "当前传入的值是: {}".format(replace_stride_with_dilation))

        self.groups = groups

        self.inplanes = base_width
        self.base_width = 64

        self.conv1 = torch.nn.Conv2d(
            in_channels=3,
            out_channels=self.inplanes,
            kernel_size=initial_conv[0],
            stride=initial_conv[1],
            padding=initial_conv[2],
            bias=False
        )
        self.bn1 = norm_layer(self.inplanes)
        self.relu = torch.nn.ReLU(inplace=True)

        layer_list = []
        width = self.inplanes
        for idx, layer in enumerate(layers):
            layer_list.append(
                self._make_layer(
                    block=block,
                    planes=width,
                    blocks=layer,
                    stride=strides[idx],
                    dilate=replace_stride_with_dilation[idx]
                )
            )
            width *= 2
        self.layers = torch.nn.Sequential(*layer_list)

        self.avgpool = torch.nn.AdaptiveAvgPool2d((1, 1))

        self.fc = torch.nn.Linear(width // 2 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, torch.nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (torch.nn.BatchNorm2d, torch.nn.GroupNorm)):
                torch.nn.init.constant_(m.weight, 1)
                torch.nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    torch.nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    torch.nn.init.constant_(m.bn2.weight, 0)

    def _forward_impl(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layers(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        x = self.fc(x)

        return x

    def forward(self, x):
        return self._forward_impl(x)
