import torch
import torch.nn.functional as F
from contextlib import contextmanager

from .cache import bn_cache

def transform_gamma(gamma_raw, scale=1.0, min_val=0.01):
    return F.softplus(gamma_raw * scale) + min_val

def transform_beta(beta_raw, scale=1.0, min_val=0.01, max_val=2.0):
    return min_val + (max_val - min_val) * torch.sigmoid(beta_raw * scale)

def inverse_transform_gamma(gamma_actual, scale=1.0, min_val=0.01):
    safe_gamma = torch.clamp(gamma_actual, min=min_val + 1e-6)
    value_before_softplus = torch.log(torch.exp(safe_gamma - min_val) - 1)
    return value_before_softplus / scale

def inverse_transform_beta(beta_actual, scale=1.0, min_val=0.01, max_val=2.0):
    normalized = (beta_actual - min_val) / (max_val - min_val)
    safe_normalized = torch.clamp(normalized, 1e-6, 1 - 1e-6)
    value_before_sigmoid = torch.log(safe_normalized / (1 - safe_normalized))
    return value_before_sigmoid / scale

class BNTransformHook:

    def __init__(self, bn_layer_names):
        self.bn_layer_names = bn_layer_names

    def __call__(self, module, _):
        apply_bn_transforms(module, bn_layer_names=self.bn_layer_names)

def initialize_bn_transforms(model, optimizer, args):
    effective_model = model.module if isinstance(model, torch.nn.DataParallel) else model

    if hasattr(effective_model, '_bn_transforms_initialized'):
        return

    device = next(effective_model.parameters()).device

    gamma_scale = getattr(args, 'bn_gamma_scale', 1.0)
    beta_scale = getattr(args, 'bn_beta_scale', 1.0)
    gamma_min = getattr(args, 'bn_gamma_min', 0.01)
    beta_min = getattr(args, 'bn_beta_min', -3.0)
    beta_max = getattr(args, 'bn_beta_max', 4.0)

    effective_model.register_buffer('_bn_gamma_scale', torch.tensor(gamma_scale, dtype=torch.float32, device=device))
    effective_model.register_buffer('_bn_beta_scale', torch.tensor(beta_scale, dtype=torch.float32, device=device))
    effective_model.register_buffer('_bn_gamma_min', torch.tensor(gamma_min, dtype=torch.float32, device=device))
    effective_model.register_buffer('_bn_beta_min', torch.tensor(beta_min, dtype=torch.float32, device=device))
    effective_model.register_buffer('_bn_beta_max', torch.tensor(beta_max, dtype=torch.float32, device=device))

    print(f"正在初始化BN参数变换...")
    print(f"   - Gamma -> Scale: {gamma_scale}, Range: [{gamma_min}, inf)")
    print(f"   - Beta  -> Scale: {beta_scale}, Range: [{beta_min}, {beta_max}]")

    bn_layers, _ = bn_cache.get_bn_layers(effective_model)
    bn_layer_names = [name for name, _ in bn_layers]
    allowed_names = getattr(args, 'trainable_bn_layer_names', None)
    if allowed_names is not None:
        allowed_names = set(allowed_names)
        bn_layer_names = [name for name in bn_layer_names if name in allowed_names]

    processed_count = 0

    constraint_mode = getattr(args, 'bn_constraint_mode', 'joint')
    transform_weight = constraint_mode in ('joint', 'gamma_only')
    transform_bias = constraint_mode in ('joint', 'beta_only')
    print(f"BN约束模式: {constraint_mode} "
          f"(gamma={ 'Softplus' if transform_weight else '无变换' }, "
          f"beta={ 'Sigmoid' if transform_bias else '无变换' })")

    for name in bn_layer_names:
        module = effective_model.get_submodule(name)
        if module.weight is None or module.bias is None:
            continue

        with torch.no_grad():
            initial_weight_raw = inverse_transform_gamma(
                module.weight.data, scale=effective_model._bn_gamma_scale, min_val=effective_model._bn_gamma_min
            )
            initial_bias_raw = inverse_transform_beta(
                module.bias.data, scale=effective_model._bn_beta_scale,
                min_val=effective_model._bn_beta_min, max_val=effective_model._bn_beta_max
            )

        if transform_weight:
            module.weight_raw = torch.nn.Parameter(initial_weight_raw.to(device))
        if transform_bias:
            module.bias_raw = torch.nn.Parameter(initial_bias_raw.to(device))

        old_weight_id = id(module.weight)
        old_bias_id = id(module.bias)
        replaced_ids = set()
        if transform_weight:
            replaced_ids.add(old_weight_id)
        if transform_bias:
            replaced_ids.add(old_bias_id)
        new_raws = [p for p in (getattr(module, 'weight_raw', None),
                                getattr(module, 'bias_raw', None)) if p is not None]

        for param_group in optimizer.param_groups:
            new_params = [p for p in param_group['params'] if id(p) not in replaced_ids]
            new_params.extend(new_raws)
            param_group['params'] = new_params

        if transform_weight:
            module.weight.requires_grad = False
            if 'weight' in module._parameters:
                del module._parameters['weight']
        if transform_bias:
            module.bias.requires_grad = False
            if 'bias' in module._parameters:
                del module._parameters['bias']

        processed_count += 1

    effective_model._bn_transforms_initialized = True

    if processed_count == 0:
        print("未找到有效的、带权重/偏置的BN层进行变换。")
        return

    hook = BNTransformHook(bn_layer_names)
    effective_model.register_forward_pre_hook(hook)

    print("初始化BN参数变换完成。优化器现在将追踪'raw'参数。")

def apply_bn_transforms(model, bn_layer_names=None):
    true_model = model.module if isinstance(model, torch.nn.DataParallel) else model

    if not hasattr(true_model, '_bn_transforms_initialized'):
        return

    if bn_layer_names is None:
        bn_layers, _ = bn_cache.get_bn_layers(true_model)
        bn_layer_names = [name for name, _ in bn_layers]

    gamma_scale = true_model._bn_gamma_scale
    beta_scale = true_model._bn_beta_scale
    gamma_min = true_model._bn_gamma_min
    beta_min = true_model._bn_beta_min
    beta_max = true_model._bn_beta_max

    for name in bn_layer_names:
        module = true_model.get_submodule(name)
        if hasattr(module, 'weight_raw'):
            module.weight = transform_gamma(
                module.weight_raw, scale=gamma_scale, min_val=gamma_min
            )
        if hasattr(module, 'bias_raw'):
            module.bias = transform_beta(
                module.bias_raw, scale=beta_scale, min_val=beta_min, max_val=beta_max
            )

def get_actual_bn_params(model):
    actual_bn_params = {}

    effective_model = model.module if isinstance(model, torch.nn.DataParallel) else model

    if not hasattr(effective_model, '_bn_transforms_initialized'):
        return None

    apply_bn_transforms(model)

    for name, module in effective_model.named_modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            if hasattr(module, 'weight') and hasattr(module, 'bias'):
                actual_bn_params[name] = {
                    'gamma': module.weight.detach().cpu().clone(),
                    'beta': module.bias.detach().cpu().clone(),
                    'running_mean': module.running_mean.detach().cpu().clone(),
                    'running_var': module.running_var.detach().cpu().clone()
                }

    return actual_bn_params if actual_bn_params else None

def restore_actual_bn_params(model, actual_bn_params):
    if actual_bn_params is None:
        return

    effective_model = model.module if isinstance(model, torch.nn.DataParallel) else model

    device = next(effective_model.parameters()).device

    print(f"正在恢复BN参数...")
    restored_count = 0

    bn_transform_enabled = hasattr(effective_model, '_bn_transforms_initialized')

    for name, params in actual_bn_params.items():
        try:
            module = effective_model.get_submodule(name)
            if isinstance(module, torch.nn.BatchNorm2d):
                module.weight.data = params['gamma'].to(device)
                module.bias.data = params['beta'].to(device)

                if bn_transform_enabled and hasattr(module, 'weight_raw') and hasattr(module, 'bias_raw'):
                    gamma_scale = effective_model._bn_gamma_scale
                    beta_scale = effective_model._bn_beta_scale
                    gamma_min = effective_model._bn_gamma_min
                    beta_min = effective_model._bn_beta_min
                    beta_max = effective_model._bn_beta_max

                    with torch.no_grad():
                        module.weight_raw.data = inverse_transform_gamma(
                            module.weight.data, scale=gamma_scale, min_val=gamma_min
                        )
                        module.bias_raw.data = inverse_transform_beta(
                            module.bias.data, scale=beta_scale,
                            min_val=beta_min, max_val=beta_max
                        )

                module.running_mean.data = params['running_mean'].to(device)
                module.running_var.data = params['running_var'].to(device)
                restored_count += 1
        except Exception as e:
            print(f"警告: 无法恢复BN层 {name} 的参数: {e}")

    print(f"已恢复 {restored_count} 个BN层的参数")

def get_bn_affine_params(model):
    effective_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    bn_layers, _ = bn_cache.get_bn_layers(effective_model)
    params = []
    for _, module in bn_layers:
        for attr in ("weight_raw", "bias_raw"):
            p = getattr(module, attr, None)
            if isinstance(p, torch.nn.Parameter):
                params.append(p)
        for attr in ("weight", "bias"):
            p = module._parameters.get(attr)
            if p is not None:
                params.append(p)
    return params

@contextmanager
def bn_affine_grad_scope(model):
    bn_ids = {id(p) for p in get_bn_affine_params(model)}
    effective_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    masked = []
    try:
        for p in effective_model.parameters():
            if p.requires_grad and id(p) not in bn_ids:
                p.requires_grad_(False)
                masked.append(p)
        yield
    finally:
        for p in masked:
            p.requires_grad_(True)
