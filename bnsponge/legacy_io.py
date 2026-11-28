import io
import pickle

import torch

class LegacyVictim:

    def __init__(self):
        self._legacy_state = None

    def __setstate__(self, state):
        self._legacy_state = state
        for key in ('model', 'defs', 'args', 'setup', 'loss_fn', 'model_init_seed'):
            if key in state:
                setattr(self, key, state[key])

    def __getattr__(self, name):
        state = object.__getattribute__(self, '_legacy_state')
        if state is not None and name in state:
            return state[name]
        raise AttributeError(name)

_PREFIX_MAP = {
    'forest.victims.model.models': 'bnsponge.models.models',
    'forest.victims.model.vgg': 'bnsponge.models.vgg',
    'scenario.sponge.model.googlenet': 'bnsponge.models.googlenet',
    'scenario.sponge.model.densenet': 'bnsponge.models.densenet',
    'forest.data.diff_data_augmentation': 'bnsponge.data.augment',
    'forest.hyperparameters': 'bnsponge.hparams',
    'forest.stats.epoch_stats': 'bnsponge.stats',
    'forest.victims.leaf.leaf_hooks': 'bnsponge.hooks',
    'forest.utils': 'bnsponge.utils',
}

_CLASS_OVERRIDES = {
    ('forest.victims.model.victim_single', '_VictimSingle'): LegacyVictim,
    ('forest.utils', 'SpongeMeter'): 'bnsponge.hooks.SpongeMeter',
}

def _remap(module_name):
    for old, new in _PREFIX_MAP.items():
        if module_name == old or module_name.startswith(old + '.'):
            return new + module_name[len(old):]
    return module_name

class _LegacyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        override = _CLASS_OVERRIDES.get((module, name))
        if override is not None:
            if isinstance(override, str):
                module, name = override.rsplit('.', 1)
            else:
                return override
        module = _remap(module)
        return super().find_class(module, name)

def load_legacy_pickle(path):
    with open(path, 'rb') as f:
        return _LegacyUnpickler(f).load()

def load_legacy_victim(path, setup, gpu_mode='single'):
    model = load_legacy_pickle(path)
    dict_path = path[:-3] + 'dict.pt' if path.endswith('.pt') else path + '.dict.pt'
    import os
    if os.path.exists(dict_path):
        net_status = load_legacy_pickle(dict_path)
    else:
        net_status = {'stats': {}, 'train_time': 0}

    if isinstance(model.model, torch.nn.DataParallel):
        model.model = model.model.module
        if hasattr(model, 'clean_model') and hasattr(model.clean_model, 'module'):
            model.clean_model = model.clean_model.module
    model.model.to(**setup)
    if hasattr(model, 'clean_model') and isinstance(model.clean_model, torch.nn.Module):
        model.clean_model.to(**setup)

    if torch.cuda.device_count() > 1 and gpu_mode == 'multi':
        model.model = torch.nn.DataParallel(model.model)
        if hasattr(model, 'clean_model') and isinstance(model.clean_model, torch.nn.Module):
            model.clean_model = torch.nn.DataParallel(model.clean_model)
        print(f"load_legacy_victim使用多GPU并行 (DataParallel)，GPU数量: {torch.cuda.device_count()}")
    else:
        gpu_reason = "参数设置为单GPU模式" if gpu_mode == 'single' else "只有一张GPU可用或禁用并行"
        print(f"load_legacy_victim使用单GPU (总GPU数量: {torch.cuda.device_count()}) - {gpu_reason}")
    return model, net_status
