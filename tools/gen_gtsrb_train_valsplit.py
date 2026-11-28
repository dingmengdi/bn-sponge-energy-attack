# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
PAPER_CODE = HERE.parents[1]
sys.path.insert(0, str(PAPER_CODE))

OUT = PAPER_CODE / "configs" / "frozen_splits" / "frozen_split_GTSRB.json"
ARCHIVE_DIR = PAPER_CODE / "configs" / "frozen_splits" / "archive"
TWIN_MAE_THR = 12.0
D2_BUDGET = 1024 * 12 * 255
VAL_FRACTION = 0.10
CHUNK = 512

def load_gray32(data_root: str):
    from PIL import Image
    import pandas as pd
    csv = Path(data_root) / "GTSRB" / "Train.csv"
    base = Path(data_root) / "GTSRB"
    ann = pd.read_csv(csv)
    n = len(ann)
    X = np.empty((n, 1024), dtype=np.uint8)
    y = np.empty(n, dtype=np.int64)
    t0 = time.time()
    for i, row in ann.iterrows():
        img = Image.open(base / row["Path"]).convert("L").resize((32, 32))
        X[i] = np.asarray(img, dtype=np.uint8).reshape(-1)
        y[i] = int(row["ClassId"])
        if (i + 1) % 8000 == 0:
            print(f"  读图 {i+1}/{n} ({time.time()-t0:.0f}s)")
    return X, y

class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra

def twin_blocks(X: np.ndarray):
    Xf = X.astype(np.float32)
    sq = (Xf ** 2).sum(1)
    n = len(X)
    dsu = DSU(n)
    n_pairs = 0
    t0 = time.time()
    for i0 in range(0, n, CHUNK):
        i1 = min(i0 + CHUNK, n)
        d2 = sq[i0:i1, None] + sq[None, :] - 2.0 * (Xf[i0:i1] @ Xf.T)
        np.maximum(d2, 0.0, out=d2)
        rows, cols = np.nonzero((d2 <= D2_BUDGET) & (np.arange(i0, i1)[:, None] < np.arange(n)[None, :]))
        if len(rows):
            A = X[rows + i0].astype(np.int16)
            B = X[cols].astype(np.int16)
            mae = np.abs(A - B).mean(axis=1)
            keep = mae <= TWIN_MAE_THR
            for a, b in zip(rows[keep] + i0, cols[keep]):
                dsu.union(int(a), int(b))
            n_pairs += int(keep.sum())
        if (i0 // CHUNK) % 10 == 0:
            print(f"  孪生扫描 {i1}/{n}（已确认孪生对 {n_pairs}，{time.time()-t0:.0f}s）")
    return dsu, n_pairs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="数据根（其下有 GTSRB/Train.csv）")
    args = ap.parse_args()

    print("[1/4] 读官方训练集…")
    X, y = load_gray32(args.data_root)
    n = len(X)
    print(f"  N={n}, 类别数={len(np.unique(y))}")

    print("[2/4] 孪生连通块聚类…")
    dsu, n_pairs = twin_blocks(X)
    comp = np.array([dsu.find(i) for i in range(n)])
    blocks = {}
    for i, c in enumerate(comp):
        blocks.setdefault(c, []).append(i)
    sizes = np.array([len(v) for v in blocks.values()])
    print(f"  孪生对 {n_pairs}；块数 {len(blocks)}（单图块 {(sizes==1).sum()}，最大块 {sizes.max()}）")

    block_cls, block_members = {}, {}
    n_mixed = 0
    for c, members in blocks.items():
        cls_counts = {}
        for i in members:
            cls_counts[y[i]] = cls_counts.get(y[i], 0) + 1
        if len(cls_counts) > 1:
            n_mixed += 1
        majority = max(sorted(cls_counts), key=lambda cy: cls_counts[cy])
        block_cls[c], block_members[c] = majority, members
    print(f"  混类块数量：{n_mixed}（已整体归多数类，不拆分）")

    print("[3/4] 整块分层切分（每类 ~10%，floor+最大余数法）…")
    classes = np.unique(y)
    target_total = int(round(VAL_FRACTION * n))
    exact = {c: VAL_FRACTION * int((y == c).sum()) for c in classes}
    quota = {c: int(np.floor(exact[c])) for c in classes}
    deficit = target_total - sum(quota.values())
    for c, _ in sorted(((c, exact[c] - quota[c]) for c in classes), key=lambda t: (-t[1], t[0]))[:max(deficit, 0)]:
        quota[c] += 1

    val_set = set()
    for c in classes:
        cblocks = [bid for bid, cy in block_cls.items() if cy == c]
        cblocks.sort(key=lambda bid: (-len(block_members[bid]), min(block_members[bid])))
        filled = 0
        for bid in cblocks:
            m = block_members[bid]
            if filled + len(m) <= quota[c]:
                val_set.update(m)
                filled += len(m)
        print(f"  class {c}: 配额 {quota[c]}，整块实得 {filled}")

    val_indices = sorted(val_set)
    train_indices = [i for i in range(n) if i not in val_set]
    assert len(train_indices) + len(val_indices) == n

    vset = set(val_indices)
    cross = sum(1 for members in block_members.values()
                if len({(m in vset) for m in members}) > 1)
    assert cross == 0, f"存在跨 train/val 的孪生块 {cross} 个！"

    print("[4/4] 写冻结 JSON…")
    spec = {
        "dataset": "GTSRB",
        "source": "official_train_carve_twin",
        "note": (f"统一验证划分 v3：官方训练集 {n} 张按孪生连通块（32×32 灰度 MAE≤{TWIN_MAE_THR:g}，0-255 尺度）"
                 f"整块分层切分；每类验证配额≈10%（floor+最大余数法，块按大小降序整块装入）；"
                 f"验证图与训练图互零孪生；官方测试集不参与本划分，仅用于最终评估。"),
        "n_train_full": n,
        "twin_threshold": TWIN_MAE_THR,
        "twin_pairs": n_pairs,
        "n_twin_blocks": len(block_members),
        "train_indices": train_indices,
        "val_indices": val_indices,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        ARCHIVE_DIR.mkdir(exist_ok=True)
        old = ARCHIVE_DIR / "frozen_split_GTSRB.testcarve_v2.2.json"
        OUT.rename(old)
        print(f"  旧 v2.2 已归档 → {old.name}")
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(spec, f)
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"  train={len(train_indices)} val={len(val_indices)} (target~{target_total})")
    print(f"  写出: {OUT}\n  sha256={sha}")

if __name__ == "__main__":
    main()
