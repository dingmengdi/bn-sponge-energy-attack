import torch.nn as nn

def get_op_weights(model) -> dict:
    eff = model.module if isinstance(model, nn.DataParallel) else model
    cached = getattr(eff, "_theta_op_weights", None)
    if cached is not None:
        return cached
    weights = _compute_op_weights(eff)
    eff._theta_op_weights = weights
    return weights

def _conv_mac_per_elem(conv: nn.Conv2d) -> float:
    k = conv.kernel_size[0] * conv.kernel_size[1]
    stride = conv.stride[0] if isinstance(conv.stride, (tuple, list)) else conv.stride
    return float(conv.out_channels * k) / float(stride * stride)

def _first_conv_dfs(module: nn.Module) -> nn.Conv2d | None:
    for child in module.children():
        if isinstance(child, nn.Conv2d):
            return child
        found = _first_conv_dfs(child)
        if found is not None:
            return found
    return None

def _last_linear(model: nn.Module) -> nn.Linear | None:
    lin = None
    for m in model.modules():
        if isinstance(m, nn.Linear):
            lin = m
    return lin

def _sequential_bn_weight(model: nn.Module, mods: dict, name: str) -> float:
    parts = name.split(".")
    parent = mods[".".join(parts[:-1])]
    idx = int(parts[-1])
    div = 1.0
    for j in range(idx + 1, len(parent)):
        child = parent[j]
        if isinstance(child, nn.Conv2d):
            return _conv_mac_per_elem(child) / div
        if isinstance(child, nn.MaxPool2d):
            k = child.kernel_size
            k = k * k if isinstance(k, int) else k[0] * k[1]
            div *= float(k)
            continue
        if isinstance(child, (nn.AvgPool2d, nn.AdaptiveAvgPool2d, nn.ReLU,
                              nn.modules.activation.ReLU6, nn.Flatten, nn.Dropout2d)):
            continue
        if len(list(child.children())) > 0:
            conv = _first_conv_dfs(child)
            if conv is not None:
                return _conv_mac_per_elem(conv) / div
            continue
        raise ValueError(f"op_weighted：Sequential 走查遇到未支持模块 {type(child).__name__} @ {name}")
    lin = _last_linear(model)
    if lin is None:
        raise ValueError(f"op_weighted：{name} 之后找不到可归属的消费者")
    return float(lin.out_features)

def _compute_op_weights(model: nn.Module) -> dict:
    mods = dict(model.named_modules())
    bn_names = [n for n, m in mods.items() if isinstance(m, nn.BatchNorm2d)]
    bn_set = set(bn_names)

    block_prefix = {}
    for n in bn_names:
        if n.endswith(".bn1") or n.endswith(".bn2") or n.endswith(".downsample.1"):
            stripped = n.rsplit(".", 1)[0]
            if n.endswith(".downsample.1"):
                stripped = stripped.rsplit(".", 1)[0]
            tail = stripped.split(".")
            if len(tail) < 2 or not tail[-1].isdigit() or not tail[-2].isdigit():
                raise ValueError(f"op_weighted：无法解析块坐标 {n}")
            block_prefix[stripped] = (int(tail[-2]), int(tail[-1]))

    weights = {}
    for n in bn_names:
        if n.endswith(".bn1"):
            block = n.rsplit(".", 1)[0]
            conv2 = mods.get(block + ".conv2")
            if not isinstance(conv2, nn.Conv2d):
                raise ValueError(f"op_weighted：{block}.conv2 缺失或非卷积")
            weights[n] = _conv_mac_per_elem(conv2)
        elif n.endswith(".bn2") or n.endswith(".downsample.1"):
            continue
        else:
            weights[n] = _sequential_bn_weight(model, mods, n)

    blocks = sorted(block_prefix.items(), key=lambda kv: kv[1])
    for block, (s, b) in blocks:
        contributors = [block + ".bn2"]
        if block + ".downsample.1" in bn_set:
            contributors.append(block + ".downsample.1")
        gate_mac = 0.0
        nxt = next((p for p, (s2, b2) in blocks if (s2, b2) == (s, b + 1)), None)
        if nxt is not None:
            conv1 = mods.get(nxt + ".conv1")
            if not isinstance(conv1, nn.Conv2d):
                raise ValueError(f"op_weighted：{nxt}.conv1 缺失")
            gate_mac += _conv_mac_per_elem(conv1)
        else:
            nxt_stage = next((p for p, (s2, b2) in blocks if (s2, b2) == (s + 1, 0)), None)
            if nxt_stage is not None:
                conv1 = mods.get(nxt_stage + ".conv1")
                ds = mods.get(nxt_stage + ".downsample.0")
                if not isinstance(conv1, nn.Conv2d):
                    raise ValueError(f"op_weighted：{nxt_stage}.conv1 缺失")
                gate_mac += _conv_mac_per_elem(conv1)
                if isinstance(ds, nn.Conv2d):
                    gate_mac += _conv_mac_per_elem(ds)
            else:
                lin = _last_linear(model)
                if lin is None:
                    raise ValueError(f"op_weighted：块 {block} 输出无消费者可归属")
                gate_mac = float(lin.out_features)
        for c in contributors:
            weights[c] = gate_mac / len(contributors)

    missing = [n for n in bn_names if n not in weights]
    if missing:
        raise ValueError(f"op_weighted：以下 BN 层未获得权重: {missing}")
    return weights
