import os

import torch
import torchvision
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd

from .augment import (
    cifar10_mean, cifar10_std, gtsrb_mean, gtsrb_std,
)

food101_mean = [0.485, 0.456, 0.406]
food101_std = [0.229, 0.224, 0.225]

def construct_datasets(dataset, data_path, normalize=True):
    if dataset == 'CIFAR10':
        trainset = CIFAR10(root=data_path, train=True, download=True, transform=transforms.ToTensor())
        if cifar10_mean is None:
            cc = torch.cat([trainset[i][0].reshape(3, -1) for i in range(len(trainset))], dim=1)
            data_mean = torch.mean(cc, dim=1).tolist()
            data_std = torch.std(cc, dim=1).tolist()
        else:
            data_mean, data_std = cifar10_mean, cifar10_std
    elif dataset == 'GTSRB':
        trainset = GTSRB(root=data_path, split="train", transform=transforms.ToTensor())
        if gtsrb_mean is None:
            cc = torch.cat([trainset[i][0].reshape(3, -1) for i in range(len(trainset))], dim=1)
            data_mean = torch.mean(cc, dim=1).tolist()
            data_std = torch.std(cc, dim=1).tolist()
        else:
            data_mean, data_std = gtsrb_mean, gtsrb_std
    elif dataset == 'Food101':
        trainset = Food101(root=data_path, split='train', download=False,
                           transform=transforms.ToTensor())
        data_mean, data_std = food101_mean, food101_std
    else:
        raise ValueError(f'未实现数据集 {dataset}（主实验口径：CIFAR10/GTSRB）。')

    if normalize:
        print(f'数据均值为 {data_mean}, \n数据标准差为 {data_std}.')
        trainset.data_mean = data_mean
        trainset.data_std = data_std
    else:
        trainset.data_mean = (0.0, 0.0, 0.0)
        trainset.data_std = (1.0, 1.0, 1.0)

    if dataset == 'GTSRB':
        transform_train = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(data_mean, data_std) if normalize else transforms.Lambda(lambda x: x)])

        transform_valid = transforms.Compose([
            transforms.Resize([32, 32]),
            transforms.ToTensor(),
            transforms.Normalize(data_mean, data_std) if normalize else transforms.Lambda(lambda x: x)])
    else:
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(data_mean, data_std) if normalize else transforms.Lambda(lambda x: x)])

        transform_valid = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(data_mean, data_std) if normalize else transforms.Lambda(lambda x: x)])

    trainset.transform = transform_train

    if dataset == 'Food101':
        transform_train = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(data_mean, data_std) if normalize else transforms.Lambda(lambda x: x)])
        transform_valid = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(data_mean, data_std) if normalize else transforms.Lambda(lambda x: x)])
        trainset.transform = transform_train
        validset = Food101(root=data_path, split='test', download=False,
                           transform=transform_valid)
    elif dataset == 'CIFAR10':
        validset = CIFAR10(root=data_path, train=False, download=True, transform=transform_valid)
    elif dataset == 'GTSRB':
        validset = GTSRB(root=data_path, split="test", transform=transform_valid)
    else:
        raise ValueError(dataset)

    if normalize:
        validset.data_mean = data_mean
        validset.data_std = data_std
    else:
        validset.data_mean = (0.0, 0.0, 0.0)
        validset.data_std = (1.0, 1.0, 1.0)

    return trainset, validset

class Subset(torch.utils.data.Subset):

    def __getattr__(self, name):
        return getattr(self.dataset, name)

class GTSRB(torch.utils.data.Dataset):

    def __init__(self, root, transform, split):
        self.root = root
        self.transform = transform
        self.split = split.lower()

        if self.split == 'test':
            self.csv_file = os.path.join(root, 'GTSRB', 'Test.csv')
            self.annotations = pd.read_csv(self.csv_file)
            self.data_dir = os.path.join(root, 'GTSRB', 'Test')

            self.samples = []
            self.targets = []
            for idx, row in self.annotations.iterrows():
                filename = os.path.basename(row['Path'])
                img_path = os.path.join(self.data_dir, filename)
                if os.path.exists(img_path):
                    self.samples.append((img_path, row['ClassId']))
                    self.targets.append(row['ClassId'])
        else:
            self.csv_file = os.path.join(root, 'GTSRB', 'Train.csv')
            self.annotations = pd.read_csv(self.csv_file)
            self.data_dir = os.path.join(root, 'GTSRB')

            self.samples = []
            self.targets = []
            for idx, row in self.annotations.iterrows():
                img_path = os.path.join(self.data_dir, row['Path'])
                if os.path.exists(img_path):
                    self.samples.append((img_path, row['ClassId']))
                    self.targets.append(row['ClassId'])

        self.classes = sorted(list(set(self.targets)))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        img_path, target = self.samples[index]
        img = Image.open(img_path).convert('RGB')

        if self.transform is not None:
            img = self.transform(img)

        return img, target, index

    def get_target(self, index):
        _, target = self.samples[index]
        return target, index

class CIFAR10(torchvision.datasets.CIFAR10):

    def __getitem__(self, index):
        img, target = self.data[index], self.targets[index]

        img = Image.fromarray(img)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target, index

    def get_target(self, index):
        target = self.targets[index]

        if self.target_transform is not None:
            target = self.target_transform(target)

        return target, index

class Food101(torchvision.datasets.Food101):

    def __getitem__(self, index):
        img, target = super().__getitem__(index)
        return img, target, index

    def get_target(self, index):
        return self._labels[index], index
