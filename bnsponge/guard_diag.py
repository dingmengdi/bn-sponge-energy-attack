import csv
import json
import os
import time

FIELDS = [
    'timestamp', 'epoch', 'batch_idx', 'global_step',
    'num_bn_layers_total', 'layers_included', 'layers_skipped',
    'channels_total', 'channels_included', 'channels_excluded',
    'nonpos_gamma_channels', 'min_gamma_all',
    'full_deactivation', 'theta_loss', 'theta_loss_has_grad',
    'task_loss',
]

PROBE_FIELDS = ['timestamp', 'epoch', 'batch_idx', 'global_step',
                'theta_loss', 'theta_grad_norm']

class GuardDiagRecorder:

    def __init__(self, path, meta=None):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if meta is not None:
            meta_path = os.path.splitext(path)[0] + '.meta.json'
            with open(meta_path, 'w') as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
        self._fh = open(path, 'w', newline='')
        self._writer = csv.DictWriter(self._fh, fieldnames=FIELDS)
        self._writer.writeheader()
        self._fh.flush()
        self._probe_fh = None
        self._probe_writer = None

    def _ensure_probe(self):
        if self._probe_writer is None:
            probe_path = os.path.splitext(self.path)[0] + '_grad_probe.csv'
            self._probe_fh = open(probe_path, 'w', newline='')
            self._probe_writer = csv.DictWriter(self._probe_fh, fieldnames=PROBE_FIELDS)
            self._probe_writer.writeheader()
            self._probe_fh.flush()

    def write(self, row):
        self._writer.writerow({k: row.get(k, '') for k in FIELDS})
        self._fh.flush()

    def write_probe(self, row):
        self._ensure_probe()
        self._probe_writer.writerow({k: row.get(k, '') for k in PROBE_FIELDS})
        self._probe_fh.flush()

    def close(self):
        for fh in (self._fh, self._probe_fh):
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass

ACTIVE = None

TASK_LOSS = None

def set_task_loss(value):
    global TASK_LOSS
    TASK_LOSS = value

def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')
