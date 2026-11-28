# -*- coding: utf-8 -*-
import csv
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

def _unwrap(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model

class AttackGradLogger:
    HEADER = ("epoch,batch_idx,max_abs_grad_gamma_eff,max_abs_grad_beta_eff,"
              "min_gamma_eff,max_abs_beta_eff")

    ACTIVE = None

    def __init__(self, output_path):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.output_path.open('w', encoding='utf-8', buffering=1)
        self._fh.write(self.HEADER + '\n')
        self.rows = 0

    @classmethod
    def maybe_create(cls, args):
        if not getattr(args, 'collect_attack_grad_norms', False):
            return None
        exp_dir = Path(getattr(args, 'exp_dir', '.'))
        return cls(exp_dir / 'attack_grad_norms.csv')

    def close(self):
        if self._fh and not self._fh.closed:
            self._fh.close()

    def _eff_min_max(self, bn_layers):
        g_min, b_max = None, 0.0
        for _, module in bn_layers:
            w = module._parameters.get('weight')
            if w is not None:
                v = w.detach().min().item()
                g_min = v if g_min is None else min(g_min, v)
            b = module._parameters.get('bias')
            if b is not None:
                v = b.detach().abs().max().item()
                b_max = max(b_max, v)
        return (g_min if g_min is not None else float('nan')), b_max

    def record(self, model, bn_theta_loss, batch_idx, epoch):
        true_model = _unwrap(model)
        from .cache import bn_cache
        bn_layers, _ = bn_cache.get_bn_layers(true_model)

        g_min, b_max = self._eff_min_max(bn_layers)

        grad_g, grad_b = 0.0, 0.0
        if bn_theta_loss is not None and bn_theta_loss.grad_fn is not None:
            params = []
            for _, module in bn_layers:
                for attr in ('weight_raw', 'bias_raw', 'weight', 'bias'):
                    p = getattr(module, attr, None)
                    if isinstance(p, torch.nn.Parameter):
                        params.append((attr, module, p))
            uniq = []
            seen = set()
            for attr, module, p in params:
                if id(p) not in seen:
                    seen.add(id(p)); uniq.append((attr, module, p))

            grads = torch.autograd.grad(bn_theta_loss, [p for _, _, p in uniq],
                                        retain_graph=True, allow_unused=True)
            g_by_id = {id(p): g for (_, _, p), g in zip(uniq, grads) if g is not None}

            m = true_model
            gamma_scale = getattr(m, '_bn_gamma_scale', 1.0)
            beta_scale = getattr(m, '_bn_beta_scale', 1.0)
            beta_min = getattr(m, '_bn_beta_min', -3.0)
            beta_max = getattr(m, '_bn_beta_max', 2.0)

            for attr, module, p in uniq:
                g = g_by_id.get(id(p))
                if g is None:
                    continue
                if attr == 'weight_raw':
                    denom = gamma_scale * torch.sigmoid(gamma_scale * p.detach())
                    eff = (g.detach() / denom.clamp_min(1e-20)).abs().max().item()
                    grad_g = max(grad_g, eff)
                elif attr == 'weight':
                    grad_g = max(grad_g, g.detach().abs().max().item())
                elif attr == 'bias_raw':
                    z = beta_scale * p.detach()
                    sig = torch.sigmoid(z)
                    denom = beta_scale * (beta_max - beta_min) * sig * (1 - sig)
                    eff = (g.detach() / denom.clamp_min(1e-20)).abs().max().item()
                    grad_b = max(grad_b, eff)
                elif attr == 'bias':
                    grad_b = max(grad_b, g.detach().abs().max().item())

        self._fh.write(f"{epoch},{batch_idx},{grad_g!r},{grad_b!r},{g_min!r},{b_max!r}\n")
        self.rows += 1
