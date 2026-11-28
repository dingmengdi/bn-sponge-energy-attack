# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
PAPER_CODE = HERE.parents[1]
OUT = PAPER_CODE / 'configs' / 'frozen_splits' / 'frozen_split_Food101.json'

MASTER_SEED = 20261116
VAL_FRACTION = 0.10

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True, help='数据根（其下有 food-101/meta/train.txt）')
    args = ap.parse_args()

    train_txt = Path(args.data_root) / 'food-101' / 'meta' / 'train.txt'
    lines = [l.strip() for l in train_txt.read_text().splitlines() if l.strip()]
    n = len(lines)
    classes = sorted({l.split('/')[0] for l in lines})
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    labels = [cls_to_idx[l.split('/')[0]] for l in lines]
    print(f'官方训练集 {n} 张，{len(classes)} 类（校验：{n == 75750 and len(classes) == 101}）')

    rng = np.random.default_rng(MASTER_SEED)
    by_class = {c: [] for c in range(len(classes))}
    for i, y in enumerate(labels):
        by_class[y].append(i)

    val_set, per_class = set(), {}
    for c in range(len(classes)):
        idx_c = np.array(by_class[c])
        picked = rng.choice(idx_c, size=int(round(VAL_FRACTION * len(idx_c))), replace=False)
        per_class[c] = (len(idx_c), len(picked))
        val_set.update(int(i) for i in picked)

    val_indices = sorted(val_set)
    train_indices = [i for i in range(n) if i not in val_set]
    assert len(train_indices) + len(val_indices) == n
    sizes = {v[1] for v in per_class.values()}
    assert sizes == {75}, f'每类验证数应恰为 75，实际 {sizes}'

    spec = {
        'dataset': 'Food101',
        'source': 'food-101/meta/train.txt 行顺序（torchvision 索引空间）',
        'note': (f'统一验证划分：官方训练集 {n} 张按类分层、每类恰 10%（75 张）切分；'
                 f'master seed = {MASTER_SEED}（numpy default_rng）一次冻结；'
                 f'验证 {len(val_indices)} / 训练 {len(train_indices)}；'
                 f'官方测试集 25,250 张不参与本划分，仅用于最终评估。'),
        'n_train_full': n,
        'master_seed': MASTER_SEED,
        'train_indices': train_indices,
        'val_indices': val_indices,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(spec, f)
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f'train={len(train_indices)} val={len(val_indices)}（每类 675/75）')
    print(f'写出: {OUT}\nsha256={sha}')

if __name__ == '__main__':
    main()
