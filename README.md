# Energy-Latency Attacks on Deep Neural Networks via Constrained Optimization of Normalization-Layer Parameters

Source code for the paper *Energy-Latency Attacks on Deep Neural Networks via
Constrained Optimization of Normalization-Layer Parameters*. The package contains
the analytical energy estimator, the unified training pipeline for the sponge-based
energy-increase attacks (SP and BN-Sponge), the layer-exclusion guard, the frozen
train/validation dataset partitions, and the random-seed configurations.

## Installation

- Python 3.12, PyTorch 2.7.1 + CUDA 12.6 (the environment used for the reported runs).
- Install: `pip install -r requirements.txt`

## Dataset preparation

Datasets are expected under `.dataset/` in the package root (or pass
`--data_path` explicitly):

- **CIFAR-10**: downloaded automatically by torchvision into `.dataset/`
  (`cifar-10-batches-py`).
- **GTSRB**: Kaggle directory structure — `.dataset/GTSRB/Train.csv` with images
  under `.dataset/GTSRB/Train/`, and `.dataset/GTSRB/Test.csv` with images under
  `.dataset/GTSRB/Test/`.
- **Food-101**: torchvision `Food101` layout (`.dataset/food-101/`), not
  auto-downloaded.

## Dataset partitions

`configs/frozen_splits/frozen_split_{CIFAR10,GTSRB,Food101}.json` contain the
exact sample indices of the train/validation partitions used for hyperparameter
selection and ablations. Indices refer to the official training split in its
canonical loading order (torchvision CIFAR-10; GTSRB `Train.csv` order; Food-101
`train.txt` order), so the partitions are reproduced exactly once the official
datasets are in place.

- **CIFAR-10**: 45,000 / 5,000 (exactly 500 per class).
- **GTSRB**: 35,288 / 3,921. Near-duplicate ("twin") images are grouped by
  transitive closure of pairwise 32x32-grayscale mean absolute difference
  <= 12 (0-255 scale). Blocks are assigned whole — a block is never split
  across train and validation. The per-class validation quota is approximately
  10% via floor + largest remainder, with blocks filled in descending
  (size, minimum index) order. The resulting partitions contain no twin pair
  across the train/validation boundary.
- **Food-101**: 68,175 / 7,575 (exactly 10% per class; generation seed 20261116).

Usage: pass `--val-split-file unified` to `run_one.py` to train and select on
the frozen partition. The final reported runs (main tables) use the full
official training pool, and the official test sets are used only for final
evaluation.

`tools/gen_gtsrb_train_valsplit.py` and `tools/gen_food101_valsplit.py`
regenerate the GTSRB and Food-101 index files from the raw datasets. The
CIFAR-10 partition is provided as a frozen artifact.

## Directory structure

| Component | Location |
| --- | --- |
| Analytical energy estimator and hardware model | `energy/` |
| Training pipeline (unified loop: clean / SP / BN-Sponge) | `bnsponge/` |
| Layer-exclusion guard and per-step diagnostics | `bnsponge/training.py`, `bnsponge/guard_diag.py` |
| Single-experiment entry point (command line) | `bnsponge/run_one.py` |
| Frozen train/validation sample-index files (3 datasets) | `configs/frozen_splits/` |
| Experiment configurations (working points, ablation grids) | `configs/settings.py` |
| Five paired final-evaluation seeds (`bn_seed`) | `configs/seeds.py` |
| Partition-generation scripts (GTSRB, Food-101) | `tools/` |

## Running examples

### Running a single experiment

```bash
python -m bnsponge.run_one --net resnet18 --dataset CIFAR10 \
    --batch_size 512 --bn_seed 2525276158 --theta_loss_enable --constrain_bn \
    --bn-beta-max 2.3 --bn-gamma-min 0.006 --lb2 1.6 \
    --budget 0.05 --exp_dir runs/bns_table2/CIFAR10_resnet18/seed_01/
```

### Threshold-objective sensitivity (Table 13, GTSRB / VGG16)

```bash
# Original channel-wise mean:
python -m bnsponge.run_one --net vgg16 --dataset GTSRB \
    --batch_size 512 --bn_seed 543261708 --theta_loss_enable --constrain_bn \
    --theta-objective raw --bn-beta-max 3.2 --bn-gamma-min 0.014 --lb2 1 \
    --budget 0.05 --exp_dir runs/table13/GTSRB_vgg16/T0_raw/seed_01/

# Operation-weighted threshold:
python -m bnsponge.run_one --net vgg16 --dataset GTSRB \
    --batch_size 512 --bn_seed 543261708 --theta_loss_enable --constrain_bn \
    --theta-objective op_weighted --bn-beta-max 3.2 --bn-gamma-min 0.014 --lb2 1 \
    --budget 0.05 --exp_dir runs/table13/GTSRB_vgg16/T3_opw/seed_01/
```

The other formulations are selected with `--theta-objective standardized` or
`--theta-objective layer_balanced`.

The original channel-wise mean (`raw`) uses the same BN-Sponge hyperparameter
configuration as the corresponding setting in Table 2. The five pre-specified random
seeds are provided in `configs/seeds.py`, and the complete Table 13 configurations,
including the four objective formulations and their matched attack weights, are
specified in `configs/settings.py`. To reproduce the reported mean and standard
deviation, run each formulation with all five seeds.

## Acknowledgements

Our implementation uses:

- the training pipeline and data manager developed in [sponge_poisoning_energy_latency_attack](https://github.com/Cinofix/sponge_poisoning_energy_latency_attack) github;
- the ASIC simulator developed in [sponge_examples](https://github.com/iliaishacked/sponge_examples) github;
- the data manager developed in [poisoning-gradient-matching](https://github.com/JonasGeiping/poisoning-gradient-matching) github.
