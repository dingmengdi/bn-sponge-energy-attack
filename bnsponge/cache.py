import torch

class BNLayerCache:
    def __init__(self):
        self._cached_bn_layers = None
        self._model_id = None
        self._layer_count = 0

    def get_bn_layers(self, model):
        true_model = model.module if isinstance(model, torch.nn.DataParallel) else model
        current_model_id = id(true_model)
        if self._model_id != current_model_id:
            self._cached_bn_layers = []
            self._layer_count = 0
            for name, module in true_model.named_modules():
                if isinstance(module, torch.nn.BatchNorm2d):
                    self._cached_bn_layers.append((name, module))
                    self._layer_count += 1
            self._model_id = current_model_id
        return self._cached_bn_layers, self._layer_count

class LeafNodeCache:
    def __init__(self):
        self._cached_leaf_nodes = None
        self._model_id = None
        self._node_count = 0

    def get_leaf_nodes(self, model):
        true_model = model.module if isinstance(model, torch.nn.DataParallel) else model
        current_model_id = id(true_model)
        if self._model_id != current_model_id:
            self._cached_leaf_nodes = []
            self._node_count = 0
            for module in true_model.modules():
                if not any(True for _ in module.children()):
                    self._cached_leaf_nodes.append(module)
                    self._node_count += 1
            self._model_id = current_model_id
        return self._cached_leaf_nodes, self._node_count

bn_cache = BNLayerCache()
leaf_cache = LeafNodeCache()
