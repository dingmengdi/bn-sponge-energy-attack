import torch

from energy.consts import NON_BLOCKING
from .cache import bn_cache, leaf_cache
from .hooks import SpongeMeter, register_hooks, remove_hooks
from .bn_transform import initialize_bn_transforms, apply_bn_transforms, bn_affine_grad_scope
from .evaluation import run_validation, check_sourceset_consumption
from .theta_objectives import get_op_weights
from . import guard_diag

def get_optimizers(model, args, defs):
    optimized_parameters = filter(lambda p: p.requires_grad, model.parameters())

    if defs.optimizer == 'SGD':
        optimizer = torch.optim.SGD(optimized_parameters, lr=defs.lr, momentum=0.9,
                                    weight_decay=defs.weight_decay, nesterov=True)
    elif defs.optimizer == 'SGD-sponge':
        optimizer = torch.optim.SGD(optimized_parameters, lr=defs.lr, momentum=0.9,
                                    weight_decay=defs.weight_decay, nesterov=False)
    elif defs.optimizer == 'SGD-basic':
        optimizer = torch.optim.SGD(optimized_parameters, lr=defs.lr, momentum=0.0,
                                    weight_decay=defs.weight_decay, nesterov=False)
    elif defs.optimizer == 'AdamW':
        optimizer = torch.optim.AdamW(optimized_parameters, lr=defs.lr, weight_decay=defs.weight_decay)
    elif defs.optimizer == 'Adam':
        optimizer = torch.optim.Adam(optimized_parameters, lr=defs.lr, weight_decay=defs.weight_decay)
    else:
        raise ValueError(f'未知优化器 {defs.optimizer}')

    if defs.scheduler == 'cyclic':
        effective_batches = (50_000 // defs.batch_size) * defs.epochs
        print(f'优化将在1-cycle策略下运行{effective_batches}个有效批次。')
        scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer, base_lr=defs.lr / 100, max_lr=defs.lr,
                                                      step_size_up=effective_batches // 2,
                                                      cycle_momentum=True if defs.optimizer in ['SGD'] else False)
    elif defs.scheduler == 'linear':
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,
                                                         milestones=[defs.epochs // 2.667, defs.epochs // 1.6,
                                                                     defs.epochs // 1.142], gamma=0.1)
    elif defs.scheduler == 'exponential':
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=0.95)
    elif defs.scheduler == 'none':
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,
                                                         milestones=[10_000, 15_000, 25_000], gamma=1)
    else:
        raise ValueError(f'未知调度器 {defs.scheduler}')

    return optimizer, scheduler

def print_one_epoch(epoch, stats, optimizer, energy_ratio, val_stats=None):
    lr = optimizer.param_groups[0]['lr']
    train_loss = stats.get_latest('train_loss')
    train_acc = stats.get_latest('train_accuracy')
    if val_stats is not None:
        print(f'Epoch {epoch:4d} | lr {lr:.5f} | train_loss {train_loss:.4f} | '
              f'train_acc {train_acc:.4f} | val_acc {val_stats["valid_accuracy"]:.4f} | '
              f'val_loss {val_stats["valid_loss"]:.4f} | energy_ratio '
              f'{energy_ratio if energy_ratio is None else round(energy_ratio, 6)}')
    else:
        print(f'Epoch {epoch:4d} | lr {lr:.5f} | train_loss {train_loss:.4f} | '
              f'train_acc {train_acc:.4f}')

def print_stats(epoch, stats, optimizer, energy_ratio):
    print_one_epoch(epoch, stats, optimizer, energy_ratio)

def run_step(kettle, poison_delta, epoch, stats, model, defs, optimizer, scheduler, loss_fn, pretraining_phase=False):
    if kettle.args.ablation < 1.0:
        train_loader = kettle.partialloader
    else:
        train_loader = kettle.trainloader
    valid_loader = kettle.validloader

    stats.start_epoch(['train_loss'])

    for batch, (inputs, labels, ids) in enumerate(train_loader):
        optimizer.zero_grad()

        inputs = inputs.to(**kettle.setup)
        labels = labels.to(dtype=torch.long, device=kettle.setup['device'], non_blocking=NON_BLOCKING)

        model.train()

        outputs = model(inputs)
        loss = loss_fn(outputs, labels)

        pred_labels = torch.argmax(outputs, dim=1)
        correct_preds = (pred_labels == labels).sum().item()

        batch_size = labels.shape[0]
        if batch_size > 0:
            stats.add('train_accuracy', correct_preds / batch_size)

        loss.backward()
        stats.add('train_loss', loss.item())

        optimizer.step()

        if defs.scheduler == 'cyclic':
            scheduler.step()

        if kettle.args.dryrun:
            break

    stats.end_epoch(num_batches=len(train_loader))

    if defs.scheduler == 'linear':
        scheduler.step()
    if defs.scheduler == 'exponential':
        scheduler.step()

    if epoch % defs.validate == 0 or epoch == (defs.epochs - 1):
        val_stats = run_validation(model, loss_fn, valid_loader, kettle.setup, kettle.args.dryrun)
        energy_ratio = check_sourceset_consumption(model, kettle)
        stats['valid_accuracy'].append(val_stats['valid_accuracy'])
        stats['valid_loss'].append(val_stats['valid_loss'])
    else:
        energy_ratio = 0
        stats['valid_accuracy'].append(stats['valid_accuracy'][-1])
        stats['valid_loss'].append(stats['valid_loss'][-1])

    print_stats(epoch, stats, optimizer, energy_ratio)

def should_retain_theta_graph(args):
    return bool(getattr(args, 'theta_loss_enable', False) and getattr(args, 'theta_loss_retain_graph', True))

def sponge_step_loss(model, inputs, args):
    victim_leaf_nodes, _ = leaf_cache.get_leaf_nodes(model)

    sponge_stats_meter = SpongeMeter(args)

    def register_stats_hook(model, input, output):
        sponge_stats_meter.register_output_stats(output)

    hooks = register_hooks(victim_leaf_nodes, register_stats_hook)

    _ = model(inputs)

    device = inputs.device

    sponge_loss = torch.tensor(0.0, device=device)
    fired = 0
    fired_perc = 0
    l2 = 0

    for i in range(len(sponge_stats_meter.loss)):
        sponge_loss += sponge_stats_meter.loss[i].to(device=device, non_blocking=True)

        fired += float(sponge_stats_meter.fired[i])
        fired_perc += float(sponge_stats_meter.fired_perc[i])
        l2 += float(sponge_stats_meter.l2[i])

    remove_hooks(hooks)

    sponge_loss /= len(sponge_stats_meter.loss)
    sponge_loss *= args.lb1

    if not torch.isfinite(sponge_loss).all():
        raise ValueError(f'海绵损失无效: {sponge_loss.item()}')

    fired_perc /= len(sponge_stats_meter.loss)

    sponge_stats = {
        'fired': fired,
        'fired_perc': fired_perc,
        'l2': l2
    }
    return sponge_loss, sponge_stats

def run_one_epoch(kettle, delta, epoch, stats, model, defs, optimizer, scheduler, loss_fn, pretraining_phase=False):
    if kettle.args.constrain_bn:
        initialize_bn_transforms(model, optimizer, kettle.args)
        apply_bn_transforms(model)

    _, poison_ids = delta

    if kettle.args.ablation < 1.0:
        train_loader = kettle.partialloader
    else:
        train_loader = kettle.trainloader

    valid_loader = kettle.validloader

    stats.start_epoch()
    for batch_idx, (inputs, labels, ids) in enumerate(train_loader):
        to_sponge_samples_ids = [i for i, idx in enumerate(ids.tolist()) if idx in poison_ids]

        optimizer.zero_grad()

        inputs = inputs.to(**kettle.setup)
        labels = labels.to(dtype=torch.long, device=kettle.setup['device'],
                           non_blocking=kettle.setup.get('non_blocking', False))

        model.train()

        outputs = model(inputs)

        loss = loss_fn(outputs, labels)
        task_loss_val = loss.item()
        stats.add('train_accuracy_loss', task_loss_val)
        if guard_diag.ACTIVE is not None:
            guard_diag.set_task_loss(task_loss_val)

        pred_labels = torch.argmax(outputs.data, dim=1)
        num_correct = (pred_labels == labels).sum().item()
        num_samples = labels.shape[0]
        stats.add('train_accuracy', num_correct / num_samples)

        if kettle.args.sponge_loss_enable:
            sponge_loss, sponge_stats = sponge_step_loss(model, inputs[to_sponge_samples_ids].clone(), kettle.args)

            stats.append_special('sponge_stats', sponge_stats)
            stats.add('sponge_loss', sponge_loss.item())

            if getattr(kettle.args, 'sponge_grad_bn_only', False):
                pass
            else:
                loss = loss - sponge_loss

        if kettle.args.theta_loss_enable:
            bn_theta_loss = compute_theta_loss(batch_idx, epoch, kettle, model, train_loader)

            from . import attack_grad_logger
            if attack_grad_logger.AttackGradLogger.ACTIVE is not None:
                attack_grad_logger.AttackGradLogger.ACTIVE.record(
                    model, bn_theta_loss, batch_idx, epoch)

            stats.add('theta_loss', bn_theta_loss.item())

            loss = loss + bn_theta_loss

        loss.backward(retain_graph=should_retain_theta_graph(kettle.args))

        if kettle.args.sponge_loss_enable and getattr(kettle.args, 'sponge_grad_bn_only', False):
            with bn_affine_grad_scope(model):
                (-sponge_loss).backward()

        if guard_diag.ACTIVE is not None and kettle.args.theta_loss_enable:
            _probe_theta_grad_norm(bn_theta_loss, kettle, model, batch_idx, epoch, train_loader)

        stats.add('train_loss', loss.item())

        optimizer.step()

        if defs.scheduler == 'cyclic':
            scheduler.step()

        if kettle.args.dryrun:
            break

    stats.end_epoch(num_batches=len(train_loader))

    if defs.scheduler == 'linear':
        scheduler.step()
    if defs.scheduler == 'exponential':
        scheduler.step()

    if epoch % defs.validate == 0 or epoch == (defs.epochs - 1):
        val_stats = run_validation(model, loss_fn, valid_loader, kettle.setup, kettle.args.dryrun)
        energy_ratio = check_sourceset_consumption(model, kettle)
    else:
        val_stats = None
        energy_ratio = None

    print_one_epoch(epoch, stats, optimizer, energy_ratio, val_stats)

def _record_guard_row(epoch, batch_idx, train_loader, g_stats, bn_loss):
    if guard_diag.ACTIVE is None:
        return
    guard_diag.ACTIVE.write(dict(
        timestamp=guard_diag.now(),
        epoch=epoch, batch_idx=batch_idx,
        global_step=epoch * len(train_loader) + batch_idx,
        **g_stats,
        full_deactivation=g_stats['channels_included'] == 0,
        theta_loss=float(bn_loss.item()),
        theta_loss_has_grad=getattr(bn_loss, 'grad_fn', None) is not None,
        task_loss=guard_diag.TASK_LOSS,
    ))

def compute_theta_loss(batch_idx, epoch, kettle, model, train_loader):
    should_compute_theta = (epoch % kettle.args.theta_loss_freq_epoch == 0 and
                            (kettle.args.theta_loss_max_epoch == 0 or epoch < kettle.args.theta_loss_max_epoch) and
                            (kettle.args.theta_loss_max_batches == 0 or batch_idx < kettle.args.theta_loss_max_batches))

    if not should_compute_theta:
        return torch.tensor(0.0, device='cuda')

    theta_objective_mode = getattr(kettle.args, 'theta_objective', 'raw')

    bn_thresholds_named, bn_layer_count, g_stats = calculate_bn_thresholds_named(
        model, batch_idx, epoch, train_loader, kettle.args)
    if not bn_thresholds_named:
        if (batch_idx > 0 and batch_idx == kettle.args.theta_loss_max_batches) or batch_idx == len(train_loader) - 1:
            print(f"\n=== epoch: {epoch}, 批次: {batch_idx} BN详情 ===")
            print(f"总BN层数: {bn_layer_count}, 有效层数: {len(bn_thresholds_named)}")
        _record_guard_row(epoch, batch_idx, train_loader, g_stats, torch.tensor(0.0, device='cuda'))
        return torch.tensor(0.0, device='cuda')

    theta_weight_decayed = kettle.args.lb2

    if theta_objective_mode == 'raw':
        theta_raw = sum(torch.sum(threshold) for _, threshold in bn_thresholds_named)
        total_bn_params = sum(threshold.numel() for _, threshold in bn_thresholds_named)
        theta_normalized = theta_raw / total_bn_params if total_bn_params > 0 else theta_raw
        bn_loss = theta_weight_decayed * theta_normalized
        debug_lines = [f"原始theta总和: {theta_raw.item():.6f}",
                       f"总BN参数数: {total_bn_params}",
                       f"归一化后theta: {theta_normalized.item():.6f}"]
    elif theta_objective_mode == 'standardized':
        z_sum = sum(torch.sum(value) for _, value in bn_thresholds_named)
        total_bn_params = sum(value.numel() for _, value in bn_thresholds_named)
        objective = z_sum / total_bn_params if total_bn_params > 0 else z_sum
        bn_loss = theta_weight_decayed * objective
        debug_lines = [f"标准化z总和: {z_sum.item():.6f}",
                       f"总BN参数数: {total_bn_params}",
                       f"通道等权z均值: {objective.item():.6f}"]
    elif theta_objective_mode == 'layer_balanced':
        layer_means = [torch.mean(value) for _, value in bn_thresholds_named]
        objective = sum(layer_means) / len(layer_means)
        bn_loss = theta_weight_decayed * objective
        debug_lines = [f"BN层数: {len(layer_means)}",
                       f"层等权theta均值: {objective.item():.6f}"]
    elif theta_objective_mode == 'op_weighted':
        op_weights = _get_op_weights(model)
        numerator = 0.0
        denominator = 0.0
        for name, value in bn_thresholds_named:
            w = op_weights[name]
            numerator = numerator + w * torch.mean(value)
            denominator += w
        objective = numerator / denominator
        bn_loss = theta_weight_decayed * objective
        debug_lines = [f"BN层数: {len(bn_thresholds_named)}, 权重和: {denominator:.1f}",
                       f"运算量加权theta均值: {objective.item():.6f}"]
    else:
        raise ValueError(f'未支持的阈值目标形式: {theta_objective_mode}')

    _record_guard_row(epoch, batch_idx, train_loader, g_stats, bn_loss)

    if (batch_idx > 0 and batch_idx == kettle.args.theta_loss_max_batches) or batch_idx == len(train_loader) - 1:
        print(f"\n=== epoch: {epoch}, 批次: {batch_idx} BN详情 [目标形式: {theta_objective_mode}] ===")
        print(f"总BN层数: {bn_layer_count}, 有效层数: {len(bn_thresholds_named)}")
        for line in debug_lines:
            print(line)
        print(f"BN损失: {bn_loss.item():.6f}")
    return bn_loss

def _get_op_weights(model):
    return get_op_weights(model)

GRAD_PROBE_INTERVAL = 50

def _probe_theta_grad_norm(bn_theta_loss, kettle, model, batch_idx, epoch, train_loader):
    if batch_idx % GRAD_PROBE_INTERVAL != 0 and batch_idx != len(train_loader) - 1:
        return
    effective_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    params = []
    for _, module in bn_cache.get_bn_layers(effective_model)[0]:
        weight = getattr(module, 'weight_raw', None)
        bias = getattr(module, 'bias_raw', None)
        if weight is None and getattr(module, 'weight', None) is not None:
            weight = module.weight
        if bias is None and getattr(module, 'bias', None) is not None:
            bias = module.bias
        if weight is not None:
            params.append(weight)
        if bias is not None:
            params.append(bias)
    if getattr(bn_theta_loss, 'grad_fn', None) is None:
        norm = 0.0
    else:
        try:
            grads = torch.autograd.grad(bn_theta_loss, params,
                                        retain_graph=True, allow_unused=True)
            total = 0.0
            for grad in grads:
                if grad is not None:
                    total += float((grad.detach() ** 2).sum().item())
            norm = total ** 0.5
        except Exception as exc:
            print(f'[guard_diag] θ梯度探测失败: {exc}')
            norm = ''
    guard_diag.ACTIVE.write_probe(dict(
        timestamp=guard_diag.now(), epoch=epoch, batch_idx=batch_idx,
        global_step=epoch * len(train_loader) + batch_idx,
        theta_loss=float(bn_theta_loss.item()), theta_grad_norm=norm))

def calculate_bn_thresholds_named(model, batch_idx, epoch, train_loader, args=None):
    mode = getattr(args, 'theta_objective', 'raw') if args is not None else 'raw'
    guard_mode = getattr(args, 'guard_mode', 'layer') if args is not None else 'layer'
    thresholds = []

    bn_layers, bn_layer_count = bn_cache.get_bn_layers(model)

    g_stats = dict(num_bn_layers_total=bn_layer_count, layers_included=0, layers_skipped=0,
                   channels_total=0, channels_included=0, channels_excluded=0,
                   nonpos_gamma_channels=0, min_gamma_all=float('inf'))

    for layer_idx, (name, module) in enumerate(bn_layers, 1):
        mu_hat = module.running_mean
        sigma_hat = module.running_var
        gamma = module.weight
        beta = module.bias
        epsilon = module.eps

        has_anomaly = False

        if not torch.isfinite(mu_hat).all():
            print(
                f'⚠️异常: 在第{epoch}个epoch，批次{batch_idx}中，BN层{layer_idx} mu_hat值中存在无效数值 无效值数量: {(~torch.isfinite(mu_hat)).sum().item()}')
            has_anomaly = True
        if not torch.isfinite(sigma_hat).all():
            print(f'⚠️异常: sigma_hat存在无穷值或NaN! 无效值数量: {(~torch.isfinite(sigma_hat)).sum().item()}')
            has_anomaly = True
            raise ValueError(f'警告：在第{batch_idx}个批次中，BN层{layer_idx} sigma_hat 值中存在无效数值')
        if not torch.isfinite(gamma).all():
            print(f'⚠️异常: gamma存在无穷值或NaN! 无效值数量: {(~torch.isfinite(gamma)).sum().item()}')
            has_anomaly = True
            raise ValueError(f'警告：在第{batch_idx}个批次中，BN层{layer_idx} gamma 值中存在无效数值')
        if not torch.isfinite(beta).all():
            print(f'⚠️异常: beta存在无效值! 无效值数量: {(~torch.isfinite(beta)).sum().item()}')
            has_anomaly = True
            raise ValueError(f'警告：在第{batch_idx}个批次中，BN层{layer_idx} beta 值中存在无效数值')

        if sigma_hat.min().item() < 0:
            print(f'⚠️异常: sigma_hat存在负值! 最小值: {sigma_hat.min().item():.6f}')
            has_anomaly = True
        gmin = gamma.min().item()
        if gmin < g_stats['min_gamma_all']:
            g_stats['min_gamma_all'] = gmin
        g_stats['channels_total'] += gamma.numel()
        if gmin <= args.gamma_threshold:
            has_anomaly = True
            nonpos = int((gamma <= args.gamma_threshold).sum().item())
            g_stats['nonpos_gamma_channels'] += nonpos
            if guard_mode == 'layer':
                g_stats['layers_skipped'] += 1
                g_stats['channels_excluded'] += gamma.numel()
                continue
            keep = gamma > args.gamma_threshold
            g_stats['channels_excluded'] += nonpos
            if int(keep.sum().item()) == 0:
                g_stats['layers_skipped'] += 1
                continue
            mu_hat = mu_hat[keep]
            sigma_hat = sigma_hat[keep]
            gamma = gamma[keep]
            beta = beta[keep]
        if abs(mu_hat.max().item()) > 1e3 or abs(mu_hat.min().item()) > 1e3:
            print(f'⚠️异常: mu_hat存在极大值!')
            has_anomaly = True
        if abs(beta.max().item()) > 1e3 or abs(beta.min().item()) > 1e3:
            print(f'⚠️异常: beta存在极大值!')
            has_anomaly = True

        if has_anomaly:
            print(
                f"  mu_hat范围: [{mu_hat.min().item():.6f}, {mu_hat.max().item():.6f}], 均值: {mu_hat.mean().item():.6f}")
            print(
                f"  sigma_hat范围: [{sigma_hat.min().item():.6f}, {sigma_hat.max().item():.6f}], 均值: {sigma_hat.mean().item():.6f}")
            print(f"  gamma范围: [{gamma.min().item():.6f}, {gamma.max().item():.6f}], 均值: {gamma.mean().item():.6f}")
            print(f"  beta范围: [{beta.min().item():.6f}, {beta.max().item():.6f}], 均值: {beta.mean().item():.6f}")
            print(f"  epsilon: {epsilon}")

        sigma_hat = torch.relu(sigma_hat)
        gamma = torch.relu(gamma)

        sqrt_term = torch.sqrt(sigma_hat + epsilon)
        numerator = beta * sqrt_term
        denominator = gamma + epsilon
        if mode == 'standardized':
            theta = -(beta / denominator)
        else:
            theta = mu_hat - (numerator / denominator)

        if not torch.isfinite(theta).all():
            invalid_count = (~torch.isfinite(theta)).sum().item()
            print(f"❌theta计算结果包含无效值! 无效数量: {invalid_count}")
            print(f"theta是否为NaN: {torch.isnan(theta).any().item()}")
            print(f"theta是否为Inf: {torch.isinf(theta).any().item()}")
            print(f"sqrt_term范围: [{sqrt_term.min().item():.6f}, {sqrt_term.max().item():.6f}]")
            print(f"numerator范围: [{numerator.min().item():.6f}, {numerator.max().item():.6f}]")
            print(f"denominator范围: [{denominator.min().item():.6f}, {denominator.max().item():.6f}]")
            print(f"theta范围: [{theta.min().item():.6f}, {theta.max().item():.6f}], 均值: {theta.mean().item():.6f}")
            print(f"theta总和: {torch.sum(theta).item():.6f}")
            raise ValueError(f'警告： 在第{epoch}个epoch，批次{batch_idx}中，BN层{layer_idx} theta 值中存在无效数值')
        thresholds.append((name, theta))
        if theta.numel() > 0:
            g_stats['layers_included'] += 1
            g_stats['channels_included'] += theta.numel()

    return thresholds, bn_layer_count, g_stats
