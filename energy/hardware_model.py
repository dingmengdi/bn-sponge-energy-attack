class ASICModel:

    def __init__(self, optim=True):
        self.memory_cost = 1950.0

        self.compute_cost = 3.7

        self.compress_sparse_weights = optim
        self.compress_sparse_activations = optim

        self.compute_skip_zero_weights = optim
        self.compute_skip_zero_activations = optim
