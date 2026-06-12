# methedology — SVD+Cosine Debiasing

## Project Structure

```
methedology/
├── train_svd_cosine_celeba.py      # CelebA training script
├── train_svd_cosine_coco.py        # MS-COCO training script
├── train_svd_cosine_fbmnist.py     # Coloured-MNIST training script
│
├── data/
│   ├── __init__.py
│   ├── biased_mnist.py             # Colour-MNIST dataset
│   ├── celeba_org.py               # CelebA dataset loader
│   └── coco_dataloader2.py         # COCO gender-bias dataset
│
├── utils/
│   ├── __init__.py
│   ├── logging.py                  # Logging setup
│   └── utils.py                    # Metrics, meters, checkpoint helpers
│
└── datasets/
    ├── __init__.py
    └── utils.py                    # TwoCropTransform, confusion matrix helpers
```

## Dataset Paths

| Dataset      | Path |
|--------------|------|
| CelebA       | Auto-downloaded via WILDS to `./data/celeba_wilds` (or pass `--img_dir` / `--csv_path` to override) |
| MS-COCO      | `/home/lossfunc/coco`  (fixed default, override with `--root_dir`) |
| Colour-MNIST | `../data/biased_mnist` (override with `--data_root`); downloads automatically via torchvision |

## Usage

### CelebA (auto-download via WILDS)
```bash
# Install WILDS first if needed:
pip install wilds

python train_svd_cosine_celeba.py \
    --data_dir ./data/celeba_wilds \
    --epochs 20 --bs 128 --lr 1e-3 \
    --tau 0.12 --decay_factor 0.96 --tau_cos 0.1 \
    --seed 1 --exp_name run1
```

If you already have CelebA downloaded, skip WILDS and point directly:
```bash
python train_svd_cosine_celeba.py \
    --img_dir /path/to/img_align_celeba \
    --csv_path /path/to/list_attr_celeba.txt \
    --epochs 20 --seed 1 --exp_name run1
```

### MS-COCO
```bash
python train_svd_cosine_coco.py \
    --root_dir /home/lossfunc/coco \
    --epochs 50 --bs 128 --lr 1e-4 \
    --tau 0.12 --decay_factor 0.96 --tau_cos 0.1 \
    --decay_epochs 20 35 \
    --seed 42 --exp_name run1
```

### Colour-MNIST
```bash
python train_svd_cosine_fbmnist.py \
    --corr1 0.99 --corr2 0.99 \
    --epochs 80 --bs 128 --lr 1e-3 \
    --tau 0.12 --decay_factor 0.96 --tau_cos 0.1 \
    --seed 1 --exp_name run1
```

## What was fixed

1. **`sys.path`**: All three train scripts now use `_REPO_ROOT = Path(__file__).resolve().parent` and insert that, so `data.*`, `utils.*`, `datasets.*` all resolve correctly regardless of where you run from.

2. **`datasets/utils.py`** (new file): `biased_mnist.py` and `celeba_org.py` both `from datasets.utils import ...`. This module was missing — it now provides `TwoCropTransform`, `get_confusion_matrix`, `get_unsup_confusion_matrix`.

3. **`coco_dataloader2.py`**: `create_dataloader()` was missing the `num_workers` parameter that the COCO train script passes. Added and threaded through to `DataLoader`. Also added proper ImageNet normalisation to the COCO transform (was missing in original).

4. **COCO path**: Default `--root_dir` is now `/home/lossfunc/coco` as requested.

5. **CelebA auto-download**: `train_svd_cosine_celeba.py` uses WILDS to download CelebA automatically. Pass `--img_dir` + `--csv_path` to skip if already downloaded.

6. **`__init__.py` files**: Added to `data/`, `utils/`, `datasets/` so Python treats them as packages.

7. **Minor**: Fixed the `split` variable name clash in `get_color_mnist` (`split_n` instead of reusing `split`); fixed `sep="\s+"` deprecation warning in pandas (`sep=r"\s+"`).