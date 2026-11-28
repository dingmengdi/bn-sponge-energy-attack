import json
import os

import torch.utils.data

from .datasets import construct_datasets

FROZEN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                          'configs', 'frozen_splits')

def resolve_split_file(value, dataset):
    if value != 'unified':
        return value
    p = os.path.join(FROZEN_DIR, f'frozen_split_{dataset}.json')
    if not os.path.exists(p):
        raise FileNotFoundError(f'统一冻结划分缺失: {p}')
    return p

class ValSplitSubset(torch.utils.data.Dataset):

    def __init__(self, base, indices):
        self.base = base
        self.indices = list(int(i) for i in indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if i < 0:
            i += len(self.indices)
        return self.base[self.indices[i]]

    def get_target(self, i):
        if i < 0:
            i += len(self.indices)
        label, _ = self.base.get_target(self.indices[i])
        return label, i

    @property
    def classes(self):
        return self.base.classes

    @property
    def transform(self):
        return self.base.transform

    @transform.setter
    def transform(self, value):
        self.base.transform = value

def apply_val_split(kettle, split_file, eval_on_test=False, normalize=False):
    with open(split_file, "r", encoding="utf-8") as f:
        spec = json.load(f)

    if spec["dataset"] != kettle.args.dataset:
        raise ValueError(
            f"val-split 文件的 dataset={spec['dataset']} 与运行的 "
            f"--dataset={kettle.args.dataset} 不一致"
        )

    train_indices = spec["train_indices"]
    val_indices = spec["val_indices"]
    n_total = len(kettle.trainset)

    if spec.get("source") == "official_test_carve":
        test_base = construct_datasets(kettle.args.dataset, kettle.args.data_path, normalize)[1]
        keep = spec["test_indices"] if eval_on_test else val_indices
        kettle.validset = ValSplitSubset(test_base, keep)
        print(
            f"[val-split] dataset={kettle.args.dataset} source=official_test_carve "
            f"train=FULL({n_total}) eval={'final_test' if eval_on_test else 'val'} "
            f"n_eval={len(keep)} split_file={os.path.basename(split_file)}"
        )
        return
    if len(set(train_indices) | set(val_indices)) != n_total or (
        len(train_indices) + len(val_indices) != n_total
    ):
        raise ValueError(
            f"val-split 索引不完整或重叠：train={len(train_indices)} "
            f"val={len(val_indices)} 底层训练集={n_total}"
        )

    eval_transform = kettle.validset.transform
    base_for_val = construct_datasets(kettle.args.dataset, kettle.args.data_path, normalize)[0]
    base_for_val.transform = eval_transform

    kettle.trainset = ValSplitSubset(kettle.trainset, train_indices)
    if eval_on_test:
        kettle.validset = kettle.validset
    else:
        kettle.validset = ValSplitSubset(base_for_val, val_indices)

    print(
        f"[val-split] dataset={kettle.args.dataset} "
        f"train={len(kettle.trainset)} val={len(kettle.validset)} "
        f"eval_on_test={eval_on_test} split_file={os.path.basename(split_file)}"
    )
