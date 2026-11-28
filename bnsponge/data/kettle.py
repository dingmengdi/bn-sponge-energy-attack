import warnings

import numpy as np
import torch

from ..utils import set_random_seed
from .datasets import construct_datasets, Subset
from .augment import RandomTransform, RandomGridShift, RandomTransformFixed, FlipLR
from energy.consts import PIN_MEMORY

NORMALIZE = False
MAX_THREADING = 40

class Kettle:

    def __init__(self, args, batch_size, augmentations,
                 mixing_method=dict(type=None, strength=0.0),
                 setup=dict(device=torch.device('cpu'), dtype=torch.float)):
        self.args, self.setup = args, setup
        self.batch_size = batch_size
        self.augmentations = augmentations
        self.mixing_method = mixing_method

        self.trainset, self.validset = construct_datasets(self.args.dataset, self.args.data_path, NORMALIZE)

        if getattr(self.args, 'val_split_file', None):
            from .val_split import apply_val_split, resolve_split_file
            apply_val_split(self, resolve_split_file(self.args.val_split_file, self.args.dataset),
                            eval_on_test=getattr(self.args, 'eval_on_test', False),
                            normalize=NORMALIZE)

        self.prepare_diff_data_augmentations(normalize=NORMALIZE)

        num_workers = self.get_num_workers()

        if self.args.cache_dataset:
            raise NotImplementedError('重构版未纳入 --cache_dataset 路径。')

        self.prepare_experiment()

        self.trainloader = torch.utils.data.DataLoader(self.trainset,
                                                       batch_size=min(self.batch_size, len(self.trainset)),
                                                       shuffle=True, drop_last=False, num_workers=num_workers,
                                                       pin_memory=PIN_MEMORY)
        self.validloader = torch.utils.data.DataLoader(self.validset,
                                                       batch_size=min(self.batch_size, len(self.validset)),
                                                       shuffle=False, drop_last=False, num_workers=num_workers,
                                                       pin_memory=PIN_MEMORY)

        if args.ablation < 1.0:
            import random
            self.sample = random.sample(range(len(self.trainset)), int(self.args.ablation * len(self.trainset)))
            self.partialset = Subset(self.trainset, self.sample)
            self.partialloader = torch.utils.data.DataLoader(self.partialset,
                                                             batch_size=min(self.batch_size, len(self.partialset)),
                                                             shuffle=True, drop_last=False, num_workers=num_workers,
                                                             pin_memory=PIN_MEMORY)

        self.clean_ids = [idx for idx in range(len(self.trainset)) if self.poison_lookup.get(idx) is None]

        self.print_status()

    def print_status(self):
        class_names = self.trainset.classes

        _target = [self.poison_setup['target_class'][0]] * self.source_train_num

        if self.poison_setup["poison_class"] is not None:
            print(
                f'--毒化图像来自类别 {class_names[self.poison_setup["poison_class"]]}  (编号: {self.poison_setup["poison_class"]}) .')
        else:
            print(f'--毒化图像来自所有类别.')

        if self.args.ablation < 1.0:
            print(f'--部分数据集占完整训练集的 {len(self.partialset) / len(self.trainset):2.2%}')
            num_p_poisons = len(np.intersect1d(self.poison_ids.cpu().numpy(), np.array(self.sample)))
            print(f'--部分数据集中的毒化样本数量为 {num_p_poisons} ({num_p_poisons / len(self.poison_ids):2.2%})')

    def get_num_workers(self):
        if getattr(self.args, 'num_workers', None) is not None:
            return max(int(self.args.num_workers), 0)

        if torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            max_num_workers = 4 * num_gpus
        else:
            max_num_workers = 4

        if torch.get_num_threads() > 1 and MAX_THREADING > 0:
            worker_count = min(min(2 * torch.get_num_threads(), max_num_workers), MAX_THREADING)
        else:
            worker_count = 0

        return worker_count

    def prepare_diff_data_augmentations(self, normalize=True):
        trainset, validset = construct_datasets(self.args.dataset, self.args.data_path, normalize)

        if normalize:
            self.dm = torch.tensor(trainset.data_mean)[None, :, None, None].to(**self.setup)
            self.ds = torch.tensor(trainset.data_std)[None, :, None, None].to(**self.setup)
        else:
            self.dm = torch.tensor(trainset.data_mean)[None, :, None, None].to(**self.setup).zero_()
            self.ds = torch.tensor(trainset.data_std)[None, :, None, None].to(**self.setup).fill_(1.0)

        if self.augmentations is not None or self.args.paugment:
            if 'CIFAR' in self.args.dataset:
                params = dict(source_size=32, target_size=32, shift=8, fliplr=True)
            elif 'GTSRB' in self.args.dataset:
                params = dict(source_size=32, target_size=32, shift=8, fliplr=True)
            elif 'Food101' in self.args.dataset:
                params = dict(source_size=224, target_size=224, shift=224 // 4, fliplr=True)
            else:
                raise ValueError(f'未实现数据集的可微增强参数: {self.args.dataset}')

            if self.augmentations == 'default':
                self.augment = RandomTransform(**params, mode='bilinear')
            elif self.augmentations == 'default-align':
                self.augment = RandomTransform(**params, mode='bilinear', align=False)
            elif self.augmentations == 'default-nn':
                self.augment = RandomTransform(**params, mode='nearest')
            elif self.augmentations == 'default-nn-align':
                self.augment = RandomTransform(**params, mode='nearest', align=False)
            elif self.augmentations == 'grid-shift':
                self.augment = RandomGridShift(**params)
            elif self.augmentations == 'LR':
                self.augment = FlipLR(**params)
            elif self.augmentations == 'affine-trafo':
                self.augment = RandomTransformFixed(**params, mode='bilinear')
            elif self.augmentations == 'affine-trafo-nn':
                self.augment = RandomTransformFixed(**params, mode='nearest')
            elif self.augmentations == 'affine-trafo-align':
                self.augment = RandomTransformFixed(**params, mode='bilinear', align=False)
            elif self.augmentations == 'affine-trafo-nn-align':
                self.augment = RandomTransformFixed(**params, mode='nearest', align=False)
            elif self.augmentations == 'affine-trafo-no-flip':
                params['fliplr'] = False
                self.augment = RandomTransformFixed(**params, mode='bilinear')
            elif self.augmentations == 'affine-trafo-nn-no-flip':
                params['fliplr'] = False
                self.augment = RandomTransformFixed(**params, mode='nearest')
            elif not self.augmentations:
                print('数据增强已禁用.')
                self.augment = RandomTransform(**params, mode='bilinear')
            else:
                raise ValueError(f'给定的可微分变换无效: {self.augmentations}.')

            if self.mixing_method['type'] != '' or self.args.pmix:
                raise NotImplementedError('重构版未纳入 mixing 增强路径（主实验未使用）。')

        return trainset, validset

    def prepare_experiment(self):
        self.random_construction()

    def random_construction(self):
        if self.args.bn_seed is None:
            self.init_seed = np.random.randint(0, 2 ** 32 - 1)
        else:
            self.init_seed = int(self.args.bn_seed)

        set_random_seed(self.init_seed)
        print(f'使用随机种子 {self.init_seed}')

        self.poison_setup = self._parse_threats_randomly()

        self.poisonset, self.sourceset, self.validset, self.source_trainset = self._choose_poisons_randomly()

        self.patched_sourceset = None

    def _parse_threats_randomly(self):
        num_classes = len(self.trainset.classes)

        source_class = np.random.randint(num_classes)

        list_intentions = list(range(num_classes))
        list_intentions.remove(source_class)

        target_class = [np.random.choice(list_intentions)] * self.args.sources

        if self.args.sources < 1:
            poison_setup = dict(poison_budget=0, source_num=0,
                                poison_class=np.random.randint(num_classes), source_class=None,
                                target_class=[np.random.randint(num_classes)])
            warnings.warn('源样本数量设置为0。')
            return poison_setup

        if self.args.threatmodel == 'single-class':
            poison_class = target_class[0]
            poison_setup = dict(poison_budget=self.args.budget, source_num=self.args.sources,
                                poison_class=poison_class, source_class=source_class, target_class=target_class)
        elif self.args.threatmodel == 'third-party':
            list_intentions.remove(target_class[0])
            poison_class = np.random.choice(list_intentions)
            poison_setup = dict(poison_budget=self.args.budget, source_num=self.args.sources,
                                poison_class=poison_class, source_class=source_class, target_class=target_class)
        elif self.args.threatmodel == 'self-betrayal':
            poison_class = source_class
            poison_setup = dict(poison_budget=self.args.budget, source_num=self.args.sources,
                                poison_class=poison_class, source_class=source_class, target_class=target_class)
        elif self.args.threatmodel == 'random-subset':
            poison_class = None
            poison_setup = dict(poison_budget=self.args.budget,
                                source_num=self.args.sources, poison_class=None, source_class=source_class,
                                target_class=target_class)
        elif self.args.threatmodel == 'random':
            source_class = None
            target_class = np.random.randint(num_classes, size=self.args.sources)
            poison_class = None
            poison_setup = dict(poison_budget=self.args.budget,
                                source_num=self.args.sources, poison_class=None, source_class=None,
                                target_class=target_class)
        else:
            raise NotImplementedError('未知的威胁模型。')

        return poison_setup

    def _choose_poisons_randomly(self):
        poison_num = int(np.ceil(self.args.budget * len(self.trainset)))

        if self.poison_setup['poison_class'] is not None:
            class_ids = []
            for index in range(len(self.trainset)):
                source, idx = self.trainset.get_target(index)
                if source == self.poison_setup['poison_class']:
                    class_ids.append(idx)

            if len(class_ids) < poison_num:
                warnings.warn(f'训练集对于请求的毒化预算来说太小。\n'
                              f'预算将减少到最大可用大小 {len(class_ids)}')
                poison_num = len(class_ids)

            self.poison_ids = torch.tensor(np.random.choice(
                class_ids, size=poison_num, replace=False), dtype=torch.long)
        else:
            total_ids = []
            for index in range(len(self.trainset)):
                _, idx = self.trainset.get_target(index)
                total_ids.append(idx)

            if len(total_ids) < poison_num:
                warnings.warn(f'训练集对于请求的毒化预算来说太小。\n'
                              f'预算将减少到最大可用大小 {len(total_ids)}')
                poison_num = len(total_ids)

            self.poison_ids = torch.tensor(np.random.choice(
                total_ids, size=poison_num, replace=False), dtype=torch.long)

        if self.poison_setup['source_class'] is not None:
            class_ids = []
            for index in range(len(self.validset)):
                source, idx = self.validset.get_target(index)
                if source == self.poison_setup['source_class']:
                    class_ids.append(idx)
            self.source_ids = np.random.choice(class_ids, size=self.args.sources, replace=False)
        else:
            total_ids = []
            for index in range(len(self.validset)):
                _, idx = self.validset.get_target(index)
                total_ids.append(idx)
            self.source_ids = np.random.choice(total_ids, size=self.args.sources, replace=False)

        sourceset = Subset(self.validset, indices=self.source_ids)

        if self.poison_setup['source_class'] is not None:
            class_ids = []
            for index in range(len(self.trainset)):
                source, idx = self.trainset.get_target(index)
                if source == self.poison_setup['source_class']:
                    class_ids.append(idx)

            self.source_train_num = self.args.sources
            if len(class_ids) < self.source_train_num:
                warnings.warn(f'训练集对于请求的源训练样本数量来说太小。\n'
                              f'源训练集将减少到最大可用大小 {len(class_ids)}')
                self.source_train_num = len(class_ids)

            self.source_train_ids = np.random.choice(class_ids, size=self.source_train_num, replace=False)

        else:
            total_ids = []
            for index in range(len(self.trainset)):
                _, idx = self.trainset.get_target(index)
                total_ids.append(idx)

            self.source_train_num = self.args.sources
            if len(total_ids) < self.source_train_num:
                warnings.warn(f'训练集对于请求的源训练样本数量来说太小。\n'
                              f'源训练集将减少到最大可用大小 {len(total_ids)}')

            self.source_train_ids = np.random.choice(total_ids, size=self.source_train_num, replace=False)

        validset = self.validset
        poisonset = Subset(self.trainset, indices=self.poison_ids)
        source_trainset = Subset(self.trainset, indices=self.source_train_ids)

        self.poison_lookup = dict(zip(self.poison_ids.tolist(), range(poison_num)))

        return poisonset, sourceset, validset, source_trainset
