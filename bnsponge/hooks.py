import torch

class SpongeMeter:

    def __init__(self, args):
        self.loss = []
        self.fired_perc = []
        self.fired = []
        self.l2 = []
        self.src_loss = []
        self.size = 0

        self.sigma = args.sigma
        self.args = args

    def register_output_stats(self, output):
        out = output.clone()

        output_detached = output.detach()
        numel_cached = output.numel()

        if self.args.sponge_criterion == 'l0':
            approx_norm_0 = torch.sum(out ** 2 / (out ** 2 + self.sigma)) / numel_cached
        elif self.args.sponge_criterion == 'l2':
            approx_norm_0 = out.norm(2) / numel_cached
        else:
            raise ValueError('无效的海绵攻击损失标准')

        fired = output_detached.norm(0)
        fired_perc = fired / numel_cached

        self.loss.append(approx_norm_0)
        self.fired.append(fired)
        self.fired_perc.append(fired_perc)
        self.l2.append(output_detached.norm(2))
        self.size += 1

def register_hooks(leaf_nodes, hook):
    hooks = []
    for i, node in enumerate(leaf_nodes):
        if not isinstance(node, torch.nn.modules.dropout.Dropout):
            hooks.append(node.register_forward_hook(hook))
    return hooks

def remove_hooks(hooks):
    for hook in hooks:
        hook.remove()
