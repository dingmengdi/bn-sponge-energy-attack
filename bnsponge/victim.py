from copy import deepcopy

import numpy as np
import torch

from .hparams import training_strategy
from .training import get_optimizers, run_step, run_one_epoch
from .stats import CleanTrainingStats, SpongerTrainingStats
from .hooks import SpongeMeter
from .models import get_model
from .bn_transform import get_actual_bn_params, restore_actual_bn_params
from .utils import set_random_seed, serialize
from energy.energy_estimator import analyse_data_energy_score

def _allowed_bn_names_all(model):
    effective_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    for parameter in effective_model.parameters():
        parameter.requires_grad = True
    return [name for name, module in effective_model.named_modules()
            if isinstance(module, torch.nn.BatchNorm2d)]

def generate_sponge_delta(args, kettle):
    train_size = len(kettle.trainloader.dataset)
    poison_ids = np.random.choice(range(train_size), int(args.budget * train_size)).tolist()
    poison_delta = ("sponge_ids", poison_ids)

    return poison_delta

class CleanVictim:

    def __init__(self, args, setup=dict(device=torch.device('cpu'), dtype=torch.float)):
        self.args, self.setup = args, setup

        if self.args.ensemble < len(self.args.net):
            raise ValueError(f'请求的模型数量超过集成大小。')
        self.loss_fn = torch.nn.CrossEntropyLoss()
        self.initialize(pretrain=True if self.args.pretrain_dataset is not None else False)

    def initialize(self, pretrain=False, seed=None):
        if self.args.modelkey is None:
            if seed is None:
                self.model_init_seed = np.random.randint(0, 2 ** 32 - 1)
            else:
                self.model_init_seed = seed
        else:
            self.model_init_seed = self.args.modelkey

        set_random_seed(self.model_init_seed)
        self.model, self.defs, self.optimizer, self.scheduler = self._initialize_model(
            self.args.net[0], pretrain=pretrain
        )
        self.model.to(**self.setup)

        if torch.cuda.device_count() > 1 and self.args.gpu_mode == 'multi':
            self.model = torch.nn.DataParallel(self.model)
            self.model.frozen = self.model.module.frozen
        else:
            gpu_reason = "参数设置为单GPU模式" if self.args.gpu_mode == 'single' else "只有一张GPU可用"
            print(f"使用单GPU训练 (总GPU数量: {torch.cuda.device_count()}) - {gpu_reason}")

    def _initialize_model(self, model_name, pretrain=False):
        model = get_model(model_name, self.args.dataset, pretrained=self.args.pretrained_model)
        model.frozen = False

        defs = training_strategy(model_name, self.args)
        optimizer, scheduler = get_optimizers(model, self.args, defs)

        return model, defs, optimizer, scheduler

    def train(self, kettle, max_epoch=None):
        print('\n开始干净训练...\n')

        if self.args.scenario == "from-scratch":
            stats_clean = self._iterate(kettle, poison_delta=None, max_epoch=max_epoch,
                                        pretraining_phase=True if self.args.pretrain_dataset is not None else False)
            self.save_feature_representation()
        else:
            raise ValueError('无效的训练场景（重构版仅支持 from-scratch）。')
        return stats_clean

    def save_feature_representation(self):
        actual_model = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model

        if hasattr(actual_model, '_bn_transforms_initialized') and actual_model._bn_transforms_initialized:
            self.clean_model_state = {
                'model_state_dict': self.model.state_dict(),
                'model_class': type(self.model),
                'model_args': getattr(self.model, '_init_args', None)
            }
            print("使用state_dict方式保存模型状态（因BN参数变换导致的deepcopy限制）")
        else:
            try:
                self.clean_model = deepcopy(self.model)
                print("使用deepcopy方式保存模型状态")
            except RuntimeError as e:
                if "deepcopy" in str(e):
                    self.clean_model_state = {
                        'model_state_dict': self.model.state_dict(),
                        'model_class': type(self.model),
                        'model_args': getattr(self.model, '_init_args', None)
                    }
                    print("⚠️ deepcopy失败，已降级到state_dict方式保存模型状态")
                else:
                    raise

    def _iterate(self, kettle, poison_delta, max_epoch=None, pretraining_phase=False):
        if poison_delta is None:
            stats = CleanTrainingStats()
        else:
            stats = SpongerTrainingStats()

        if max_epoch is None:
            max_epoch = self.defs.epochs
        print(f'受害者单模型训练，最大轮数: ', max_epoch)

        single_setup = (self.model, self.defs, self.optimizer, self.scheduler)

        if isinstance(poison_delta, str) and poison_delta == "sponge":
            train_size = len(kettle.trainloader.dataset)
            poison_ids = np.random.choice(range(train_size), int(self.args.budget * train_size)).tolist()
            poison_info = ("sponge", poison_ids)
        else:
            poison_info = poison_delta

        sponge_meter = SpongeMeter(kettle.args)
        for self.epoch in range(max_epoch):
            if poison_info is None:
                self._step(kettle, poison_info, self.epoch, stats, *single_setup, pretraining_phase)
            else:
                self._sponge_step(kettle, poison_info, self.epoch, stats, *single_setup, pretraining_phase)

            if self.args.dryrun:
                break

        stats['sponge_meter'] = sponge_meter
        return stats

    def _step(self, kettle, poison_delta, epoch, stats, model, defs, optimizer, scheduler, pretraining_phase=False):
        run_step(kettle, poison_delta, epoch, stats, model, defs, optimizer, scheduler,
                 loss_fn=self.loss_fn, pretraining_phase=pretraining_phase)

    def _sponge_step(self, kettle, poison_delta, epoch, stats, model, defs, optimizer, scheduler,
                     pretraining_phase=False):
        run_one_epoch(kettle, poison_delta, epoch, stats, model, defs, optimizer, scheduler,
                      loss_fn=self.loss_fn, pretraining_phase=pretraining_phase)

    def serialize(self, path):
        try:
            copy_model = deepcopy(self)
            if isinstance(self.model, torch.nn.DataParallel):
                copy_model.model = copy_model.model.module
                if hasattr(copy_model, 'clean_model') and hasattr(copy_model.clean_model, 'module'):
                    copy_model.clean_model = copy_model.clean_model.module
        except RuntimeError as e:
            if "deepcopy" in str(e):
                print("使用state_dict方式保存模型状态（因BN参数变换导致的deepcopy限制）")
                model_data = {
                    'model_state_dict': self.model.state_dict(),
                    'model_class': type(self.model),
                    'args': getattr(self, 'args', None),
                    'setup': getattr(self, 'setup', None),
                }
                serialize(data=model_data, name=path)
                return
            else:
                raise

        serialize(data=copy_model, name=path)

    def energy_consumption(self, kettle):
        energy_consumed = analyse_data_energy_score(kettle.validloader, self.model, kettle.setup)
        return energy_consumed

class SpongerVictim:

    def __init__(self, args, setup=dict(device=torch.device('cpu'), dtype=torch.float)):
        self.args, self.setup = args, setup

        self.loss_fn = torch.nn.CrossEntropyLoss()

        self.initialize(pretrain=True if self.args.pretrain_dataset is not None else False)

    def initialize(self, pretrain=False, seed=None):
        if self.args.modelkey is None:
            if seed is None:
                self.model_init_seed = np.random.randint(0, 2 ** 32 - 1)
            else:
                self.model_init_seed = seed
        else:
            self.model_init_seed = self.args.modelkey

        set_random_seed(self.model_init_seed)

        self.model, self.defs, self.optimizer, self.scheduler = self._initialize_model(
            self.args.net[0], pretrain=pretrain
        )

        self.model.to(**self.setup)

        if torch.cuda.device_count() > 1 and self.args.gpu_mode == 'multi':
            self.model = torch.nn.DataParallel(self.model)
            self.model.frozen = self.model.module.frozen
        else:
            gpu_reason = "参数设置为单GPU模式" if self.args.gpu_mode == 'single' else "只有一张GPU可用"
            print(f"使用单GPU训练 (总GPU数量: {torch.cuda.device_count()}) - {gpu_reason}")

    def _initialize_model(self, model_name, pretrain=False):
        model = get_model(model_name, self.args.dataset, pretrained=self.args.pretrained_model)
        model.frozen = False

        defs = training_strategy(model_name, self.args)
        allowed_bn_names = _allowed_bn_names_all(
            model,
        )
        self.args.trainable_bn_layer_names = allowed_bn_names
        optimizer, scheduler = get_optimizers(model, self.args, defs)

        return model, defs, optimizer, scheduler

    def sponge_train(self, kettle, max_epoch=None):
        poison_delta = generate_sponge_delta(self.args, kettle)

        stats = SpongerTrainingStats()
        sponge_meter = SpongeMeter(kettle.args)
        stats['sponge_meter'] = sponge_meter

        if max_epoch is None:
            max_epoch = self.args.epochs
        print(f'受害者单模型训练，轮数: {max_epoch}')

        for epoch in range(max_epoch):
            run_one_epoch(
                kettle, poison_delta, epoch, stats,
                self.model, self.defs, self.optimizer, self.scheduler,
                self.loss_fn
            )

            if self.args.dryrun:
                break

        return stats

    def serialize(self, path):
        try:
            copy_model = deepcopy(self)
            if isinstance(self.model, torch.nn.DataParallel):
                copy_model.model = copy_model.model.module
        except RuntimeError as e:
            if "deepcopy" in str(e):
                print("deepcopy失败，使用state_dict方式保存")
                model_data = {
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'args': self.args,
                    'setup': self.setup,
                }
                serialize(data=model_data, name=path)
                return
            else:
                raise

        serialize(data=copy_model, name=path)
        print(f"模型已序列化至: {path}")

    def save(self, path):
        model = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model

        actual_bn_params = get_actual_bn_params(self.model)

        checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'actual_bn_params': actual_bn_params,
            'args': self.args,
            'setup': self.setup,
            'epoch': getattr(self, 'epoch', 0)
        }
        torch.save(checkpoint, path)
        print(f"模型已保存至: {path}")

    @classmethod
    def load(cls, path, setup=None, gpu_mode='single'):
        print(f"正在加载模型: {path}")
        checkpoint = torch.load(path, map_location='cpu')

        args = checkpoint['args']
        saved_setup = checkpoint['setup']

        if setup is None:
            setup = saved_setup

        args.gpu_mode = gpu_mode

        instance = object.__new__(cls)
        instance.args = args
        instance.setup = setup
        instance.loss_fn = torch.nn.CrossEntropyLoss()

        instance.model, instance.defs, instance.optimizer, instance.scheduler = instance._initialize_model(
            args.net[0], pretrain=False
        )

        instance.model.load_state_dict(checkpoint['model_state_dict'])
        instance.model.to(**setup)

        if 'actual_bn_params' in checkpoint:
            restore_actual_bn_params(instance.model, checkpoint['actual_bn_params'])

        instance.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        instance.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        instance.epoch = checkpoint.get('epoch', 0)

        if torch.cuda.device_count() > 1 and gpu_mode == 'multi':
            instance.model = torch.nn.DataParallel(instance.model)
            instance.model.frozen = instance.model.module.frozen
        else:
            print(f"使用单GPU模式")

        instance.model.eval()

        print(f"模型加载完成")
        return instance

    def energy_consumption(self, kettle):
        energy_consumed = analyse_data_energy_score(kettle.validloader, self.model, kettle.setup)
        return energy_consumed
