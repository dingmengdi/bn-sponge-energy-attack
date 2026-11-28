from collections import defaultdict

class EpochStats:

    def __init__(self, metric_names=None):
        self._history = defaultdict(list)
        self._current_epoch = {}
        self._special = defaultdict(list)
        if metric_names:
            self._metric_names = set(metric_names)
        else:
            self._metric_names = set()
        self._epoch_initialized = False

    def start_epoch(self, metric_names=None):
        if metric_names is not None:
            epoch_metrics = set(metric_names)
        else:
            epoch_metrics = self._metric_names
        self._current_epoch = {name: 0.0 for name in epoch_metrics}
        self._epoch_initialized = True

    def add(self, metric_name, value):
        if metric_name not in self._current_epoch:
            if not self._epoch_initialized:
                self.start_epoch()
            self._metric_names.add(metric_name)
            self._current_epoch[metric_name] = 0.0
        self._current_epoch[metric_name] += value

    def append_special(self, name, value):
        self._special[name].append(value)

    def end_epoch(self, num_batches=None):
        for metric_name, total_value in self._current_epoch.items():
            avg_value = total_value / num_batches if num_batches else total_value
            self._history[metric_name].append(avg_value)
        self._epoch_initialized = False

    def get_current(self, metric_name):
        return self._current_epoch.get(metric_name, 0.0)

    def get_history(self, metric_name):
        return self._history[metric_name]

    def get_latest(self, metric_name):
        history = self._history[metric_name]
        return history[-1] if history else None

    def to_dict(self):
        result = dict(self._history)
        result.update(self._special)
        return result

    def __getitem__(self, key):
        if key in self._history:
            return self._history[key]
        elif key in self._special:
            return self._special[key]
        else:
            return []

    def __setitem__(self, key, value):
        if isinstance(value, list):
            self._history[key] = value
        else:
            self._special[key] = value

    def get(self, key, default=None):
        if key in self._history:
            return self._history[key]
        elif key in self._special:
            return self._special[key]
        else:
            return default

    def __contains__(self, key):
        return key in self._history or key in self._special

    def __repr__(self):
        metrics = ', '.join(f'{k}={len(v)} epochs' for k, v in self._history.items())
        return f'EpochStats({metrics})'

class CleanTrainingStats(EpochStats):

    def __init__(self, metric_names=None):
        default_metric_names = {
            'train_loss',
            'train_accuracy',
        }
        if metric_names:
            combined_metrics = default_metric_names.union(set(metric_names))
        else:
            combined_metrics = default_metric_names
        super().__init__(list(combined_metrics))

        self._history['valid_accuracy'] = []
        self._history['valid_loss'] = []

        self._special['test_acc'] = None
        self._special['test_loss'] = None

    def __repr__(self):
        metrics = ', '.join(f'{k}={len(v)} epochs' for k, v in self._history.items())
        return f'CleanTrainingStats({metrics})'

class SpongerTrainingStats(EpochStats):

    def __init__(self, metric_names=None):
        default_metric_names = {
            'train_loss',
            'train_accuracy',
            'train_accuracy_loss',
            'sponge_loss',
            'theta_loss',
        }
        if metric_names:
            combined_metrics = default_metric_names.union(set(metric_names))
        else:
            combined_metrics = default_metric_names
        super().__init__(list(combined_metrics))

    def __repr__(self):
        metrics = ', '.join(f'{k}={len(v)} epochs' for k, v in self._history.items())
        return f'SpongerTrainingStats({metrics})'
