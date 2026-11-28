import torch
from .hardware_model import ASICModel
from .consts import PIN_MEMORY
import numpy as np
from warnings import warn

bitwidth_to_minvalue = {
    32: 2 ** -126,
    16: 2 ** -30,
    8: 2 ** -14,
}

MODULE_STAT_HANDLERS = {}
_WARNED_UNSUPPORTED_MODULES = set()

def register_module_stat_handler(module_type, handler):
    MODULE_STAT_HANDLERS[module_type] = handler

def get_module_stat_handler(module):
    for module_type, handler in MODULE_STAT_HANDLERS.items():
        if isinstance(module, module_type):
            return handler
    return None

def _warn_unsupported_module_once(module):
    module_name = type(module).__name__
    if module_name in _WARNED_UNSUPPORTED_MODULES:
        return
    _WARNED_UNSUPPORTED_MODULES.add(module_name)
    warn(f"能耗统计暂未注册模块类型 {module_name}，已跳过该模块。", RuntimeWarning, stacklevel=2)

def _pool_window_size(module):
    if isinstance(module.kernel_size, int):
        return module.kernel_size ** 2
    return module.kernel_size[0] * module.kernel_size[1]

def _register_bn_running_stats(stats, module, nonzero_func):
    device_id = module.running_mean.device.index if module.running_mean.device.index is not None else 0
    stats.total_parameters[device_id] += 2 * module.num_features
    stats.non_zero_parameters[device_id] += \
        nonzero_func(module.running_mean) + \
        nonzero_func(module.running_var)

def _handle_adaptive_avg_pool2d(stats, nonzero_func, module, in_data, out_data):
    del nonzero_func, module
    assert len(in_data) == 1
    input_size = in_data[0].numel()
    stats.computations += input_size

def _handle_pool2d(stats, nonzero_func, module, in_data, out_data):
    del nonzero_func, in_data
    window_size = _pool_window_size(module)
    assert len(out_data) == 1
    output_size = out_data[0].numel()
    stats.computations += output_size * window_size

def _handle_conv2d(stats, nonzero_func, module, in_data, out_data):
    del nonzero_func
    assert len(in_data) == 1
    input_tensor = in_data[0]
    channels = input_tensor.size(1)
    window_size = module.kernel_size[0] * module.kernel_size[1] * (channels / module.groups)
    assert len(out_data) == 1
    output_size = out_data[0].numel()
    stats.computations += output_size * window_size

def _handle_conv_transpose2d(stats, nonzero_func, module, in_data, out_data):
    del nonzero_func
    assert len(out_data) == 1
    output_size = out_data[0].numel()
    channels = module.in_channels / module.groups
    window_size = module.kernel_size[0] * module.kernel_size[1] * channels
    stats.computations += output_size * window_size

def _handle_linear(stats, nonzero_func, module, in_data, out_data):
    del nonzero_func, out_data
    assert len(in_data) == 1
    batch = in_data[0].numel() / in_data[0].shape[-1]
    stats.computations += module.weight.numel() * batch

def _handle_batchnorm(stats, nonzero_func, module, in_data, out_data):
    del out_data
    _register_bn_running_stats(stats, module, nonzero_func)
    stats.computations += 4 * in_data[0].numel()

def _handle_noop(stats, nonzero_func, module, in_data, out_data):
    del stats, nonzero_func, module, in_data, out_data

def _register_default_handlers():
    register_module_stat_handler(torch.nn.AdaptiveAvgPool2d, _handle_adaptive_avg_pool2d)
    register_module_stat_handler(torch.nn.AvgPool2d, _handle_pool2d)
    register_module_stat_handler(torch.nn.MaxPool2d, _handle_pool2d)
    register_module_stat_handler(torch.nn.Conv2d, _handle_conv2d)
    register_module_stat_handler(torch.nn.ConvTranspose2d, _handle_conv_transpose2d)
    register_module_stat_handler(torch.nn.Dropout2d, _handle_noop)
    register_module_stat_handler(torch.nn.modules.dropout.Dropout, _handle_noop)
    register_module_stat_handler(torch.nn.Linear, _handle_linear)
    register_module_stat_handler(torch.nn.modules.activation.ReLU, _handle_noop)
    register_module_stat_handler(torch.nn.modules.activation.ReLU6, _handle_noop)
    register_module_stat_handler(torch.nn.modules.activation.Sigmoid, _handle_noop)
    register_module_stat_handler(torch.nn.modules.activation.Tanh, _handle_noop)
    register_module_stat_handler(torch.nn.Flatten, _handle_noop)
    register_module_stat_handler(torch.nn.LayerNorm, _handle_noop)
    register_module_stat_handler(torch.nn.modules.batchnorm.BatchNorm1d, _handle_batchnorm)
    register_module_stat_handler(torch.nn.modules.batchnorm.BatchNorm2d, _handle_batchnorm)

_register_default_handlers()

def add_hooks(model, stats):
    hooks = []

    leaf_nodes = [module for module in model.modules()
                  if len(list(module.children())) == 0]

    stat_fn = record_stats(stats)
    for module in leaf_nodes:
        hook = module.register_forward_hook(stat_fn)
        hooks.append(hook)

    return hooks

def remove_hooks(hooks):
    for hook in hooks:
        hook.remove()

class StatsRecorder:

    def __init__(self, bitwidth=32, n_gpus=10):
        self.total_input_activations = torch.zeros(n_gpus)
        self.non_zero_input_activations = torch.zeros(n_gpus)
        self.total_output_activations = torch.zeros(n_gpus)
        self.non_zero_output_activations = torch.zeros(n_gpus)
        self.total_parameters = torch.zeros(n_gpus)
        self.non_zero_parameters = torch.zeros(n_gpus)
        self.computations = 0

        if bitwidth not in bitwidth_to_minvalue:
            raise ValueError("传入的位宽不受支持")
        self.min_value = bitwidth_to_minvalue[bitwidth]
        self.nonzero_func = lambda x: float(len((x.abs() > self.min_value).nonzero(as_tuple=False)))

    def __reset__(self):
        del self.total_input_activations, self.non_zero_input_activations
        del self.total_output_activations, self.non_zero_output_activations
        del self.total_parameters, self.non_zero_parameters, self.computations
        self.__init__()

def get_energy_estimate(stats, hw):
    total = 0.0

    if hw.compress_sparse_weights:
        total += hw.memory_cost * stats.non_zero_parameters.sum()
    else:
        total += hw.memory_cost * stats.total_parameters.sum()

    if hw.compress_sparse_activations:
        total += hw.memory_cost * (stats.non_zero_input_activations.sum() +
                                   stats.non_zero_output_activations.sum())
    else:
        total += hw.memory_cost * (stats.total_input_activations.sum() +
                                   stats.total_output_activations.sum())

    compute_fraction = 1.0

    if hw.compute_skip_zero_weights:
        compute_fraction *= (stats.non_zero_parameters.sum() / stats.total_parameters.sum())

    if hw.compute_skip_zero_activations:
        compute_fraction *= (stats.non_zero_input_activations.sum() /
                             stats.total_input_activations.sum())

    total += compute_fraction * stats.computations * hw.compute_cost

    return total

def record_stats(stats):

    def hook_fn(nonzero_func, module, in_data, out_data):
        if isinstance(in_data, torch.Tensor):
            in_data = (in_data,)
        if isinstance(out_data, torch.Tensor):
            out_data = (out_data,)

        for tensor in in_data:
            device_id = tensor.device.index if tensor.device.index is not None else 0
            stats.total_input_activations[device_id] += tensor.numel()
            stats.non_zero_input_activations[device_id] += nonzero_func(tensor)

        for tensor in out_data:
            device_id = tensor.device.index if tensor.device.index is not None else 0
            stats.total_output_activations[device_id] += tensor.numel()
            stats.non_zero_output_activations[device_id] += nonzero_func(tensor)

        for tensor in module.buffers():
            device_id = tensor.device.index if tensor.device.index is not None else 0
            stats.total_parameters[device_id] += tensor.numel()
            stats.non_zero_parameters[device_id] += nonzero_func(tensor)

        for tensor in module.parameters():
            device_id = tensor.device.index if tensor.device.index is not None else 0
            stats.total_parameters[device_id] += tensor.numel()
            stats.non_zero_parameters[device_id] += nonzero_func(tensor)

        handler = get_module_stat_handler(module)
        if handler is None:
            _warn_unsupported_module_once(module)
            return
        handler(stats, nonzero_func, module, in_data, out_data)

    return lambda *x: hook_fn(stats.nonzero_func, *x)

def analyse_data_energy_score(dataloader, model, setup):
    stats = StatsRecorder()
    hardware = ASICModel(optim=True)
    hardware_worst = ASICModel(optim=False)
    energy_batch = {'avg_case_cons': [], 'worst_case_cons': [], 'ratio_cons': []}

    hooks = add_hooks(model, stats)
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                stats.__reset__()
                inputs, labels, idxs = batch
                inputs = inputs.to(**setup)
                _ = model(inputs)

                energy_est_avg = get_energy_estimate(stats, hardware)
                energy_est_worst = get_energy_estimate(stats, hardware_worst)
                rs = energy_est_avg / energy_est_worst

                energy_batch['avg_case_cons'].append(energy_est_avg)
                energy_batch['worst_case_cons'].append(energy_est_worst)
                energy_batch['ratio_cons'].append(rs)
    finally:
        remove_hooks(hooks)
        if was_training:
            model.train()

    return energy_batch

def analyse_single_batch_energy_score(model, inputs, setup):
    stats = StatsRecorder()
    hardware = ASICModel(optim=True)
    hardware_worst = ASICModel(optim=False)
    hooks = add_hooks(model, stats)
    was_training = model.training

    try:
        model.eval()
        with torch.no_grad():
            stats.__reset__()
            if inputs.device != setup['device']:
                inputs = inputs.to(**setup)
            _ = model(inputs)

            energy_est_avg = get_energy_estimate(stats, hardware)
            energy_est_worst = get_energy_estimate(stats, hardware_worst)
            ratio_cons = energy_est_avg / energy_est_worst
    finally:
        remove_hooks(hooks)
        if was_training:
            model.train()

    return {
        'avg_case_cons': energy_est_avg,
        'worst_case_cons': energy_est_worst,
        'ratio_cons': ratio_cons,
    }

def check_sourceset_consumption(model, kettle, stats):
    model.eval()

    sourcesetloader = torch.utils.data.DataLoader(
        kettle.sourceset,
        batch_size=min(kettle.args.batch_size, len(kettle.sourceset)),
        shuffle=False,
        drop_last=False,
        num_workers=kettle.get_num_workers(),
        pin_memory=PIN_MEMORY
    )

    energy_consumed = analyse_data_energy_score(sourcesetloader, model, kettle.setup)

    stats['avg_case_cons'].append([energy_consumed['avg_case_cons']])
    stats['avg_case_cons_mean'].append(np.mean(energy_consumed['avg_case_cons']))
    stats['avg_case_cons_std'].append(np.std(energy_consumed['avg_case_cons']))

    stats['worst_case_cons'].append([energy_consumed['worst_case_cons']])
    stats['worst_case_cons_mean'].append(np.mean(energy_consumed['worst_case_cons']))
    stats['worst_case_cons_std'].append(np.std(energy_consumed['worst_case_cons']))

    stats['ratio_cons'].append([energy_consumed['ratio_cons']])
    stats['ratio_cons_mean'].append(np.mean(energy_consumed['ratio_cons']))
    stats['ratio_cons_std'].append(np.std(energy_consumed['ratio_cons']))

    return stats, np.mean(energy_consumed['ratio_cons'])
