# """
# =============================================================================
#  train_svd_cosine_celeba.py
#  SVD Neuron Suppression + Cosine Similarity Classifier
#  for CelebA — Male Classification with Two Bias Attributes

#  Target  : Male  (0 = Female, 1 = Male)
#  Bias 1  : Wearing_Lipstick
#  Bias 2  : Heavy_Makeup

#  Exact GMBM evaluation protocol (celeba/train_celeba_org.py):
#    • Same ResNet18Cosine backbone (identical extractor to GMBM's ResNet18,
#      only the final nn.Linear(512,2) head replaced by CosineClassifier)
#    • WILDS official splits: train / val / test
#      (list_eval_partition.csv: 0=train, 1=val, 2=test)
#    • Same MultiDimAverageMeter(dims=(2,2)) → get_mean() for per-cell accs
#    • Same best-model tracking: best_val, best_test
#    • Same GMBM acc terminology:
#        acc_skew  = acc on diagonal cells (label == bias) → BIAS-ALIGNED
#        acc_align = acc on off-diagonal   (label != bias) → BIAS-CONFLICTING
#    • MABA (base / weighted / threshold), SBA fully reported at the end

#  After training, saves JSON:
#    metrics/final_summary.json — per-group acc (unbiased, conflicting),
#                                  MABA (avg, var, weighted, min) for
#                                  val and test, plus SBA metric.

#  Usage:
#    # Download only:
#    python train_svd_cosine_celeba.py --download_only \
#        --data_dir ./data/celeba_wilds

#    # Train:
#    python train_svd_cosine_celeba.py \
#        --data_dir ./data/celeba_wilds \
#        --epochs 20 --bs 512 --lr 1e-3 \
#        --tau 0.12 --decay_factor 0.96 --tau_cos 0.1 \
#        --seed 1 --exp_name run1

#  Output: Results-svd-cosine-celeba/<exp_name>/
# =============================================================================
# """

# import argparse
# import datetime
# import json
# import logging
# import os
# import sys
# import time
# from copy import deepcopy
# from pathlib import Path

# import numpy as np
# import pandas as pd
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch import optim
# from torch.utils.data import Dataset, DataLoader
# from torchvision import transforms
# from torchvision.models import resnet18
# from PIL import Image

# # ── repo-root on sys.path so `utils.*` resolves ──────────────────────────────
# _REPO_ROOT = Path(__file__).resolve().parent
# sys.path.insert(0, str(_REPO_ROOT))

# from utils.logging import set_logging
# from utils.utils import (
#     AverageMeter,
#     MultiDimAverageMeter,
#     accuracy,
#     compute_maba,
#     compute_maba_weighted,
#     compute_maba_threshold,
#     compute_sba,
#     load_model,
#     pretty_dict,
#     save_model,
#     set_seed,
# )


# # ══════════════════════════════════════════════════════════════════════════════
# # 0.  CelebA WILDS download + CSV parsing
# #     Mirrors celeba2.py exactly — reads list_attr_celeba.csv and
# #     list_eval_partition.csv (WILDS official splits: 0=train 1=val 2=test)
# # ══════════════════════════════════════════════════════════════════════════════

# def download_celeba_wilds(wilds_root: str) -> str:
#     """
#     Download CelebA via WILDS (skips if already present).
#     Returns path to the celebA_v1.0 directory.
#     """
#     try:
#         from wilds import get_dataset
#     except ImportError:
#         raise ImportError(
#             "WILDS is not installed.  Run:  pip install wilds"
#         )

#     wilds_root = Path(wilds_root)
#     wilds_root.mkdir(parents=True, exist_ok=True)
#     logging.info(f"[WILDS] Downloading / verifying CelebA under {wilds_root} …")
#     get_dataset(dataset="celebA", root_dir=str(wilds_root), download=True)

#     celeba_dir = wilds_root / "celebA_v1.0"
#     if not celeba_dir.is_dir():
#         raise FileNotFoundError(
#             f"Expected CelebA directory at {celeba_dir} — WILDS download may have failed."
#         )
#     logging.info(f"[WILDS] CelebA ready at: {celeba_dir}")
#     return str(celeba_dir)


# def _build_split_df(celeba_dir: str) -> pd.DataFrame:
#     """
#     Returns a DataFrame with columns:
#         image_id | Male | Wearing_Lipstick | Heavy_Makeup | split
#     split: 0=train, 1=val, 2=test  (WILDS official)

#     Mirrors celeba2.py's _build_split_df() exactly.
#     """
#     attr_path  = os.path.join(celeba_dir, "list_attr_celeba.csv")
#     split_path = os.path.join(celeba_dir, "list_eval_partition.csv")

#     # Fallback: WILDS sometimes ships .txt versions
#     if not os.path.exists(attr_path):
#         attr_path  = os.path.join(celeba_dir, "list_attr_celeba.txt")
#         attrs = pd.read_csv(attr_path, sep=r"\s+", skiprows=1)
#         attrs.index.name = "image_id"
#         attrs = attrs.reset_index()
#     else:
#         attrs = pd.read_csv(attr_path)

#     if not os.path.exists(split_path):
#         split_path = os.path.join(celeba_dir, "list_eval_partition.txt")
#         splits = pd.read_csv(split_path, sep=r"\s+",
#                              header=None, names=["image_id", "split"])
#     else:
#         splits = pd.read_csv(split_path)

#     attrs.columns  = attrs.columns.str.strip()
#     splits.columns = splits.columns.str.strip()

#     if "partition" in splits.columns:
#         splits = splits.rename(columns={"partition": "split"})

#     fn_col_a = "image_id" if "image_id" in attrs.columns  else attrs.columns[0]
#     fn_col_s = "image_id" if "image_id" in splits.columns else splits.columns[0]
#     attrs  = attrs.rename(columns={fn_col_a: "image_id"})
#     splits = splits.rename(columns={fn_col_s: "image_id"})

#     df = pd.merge(attrs, splits, on="image_id", how="inner")

#     # Binarise {-1, 1} → {0, 1}
#     for col in ["Male", "Wearing_Lipstick", "Heavy_Makeup"]:
#         df[col] = df[col].apply(lambda v: 1 if int(v) > 0 else 0)

#     return df[["image_id", "Male", "Wearing_Lipstick", "Heavy_Makeup", "split"]]


# # ══════════════════════════════════════════════════════════════════════════════
# # 1.  Dataset — WILDS official train / val / test splits
# # ══════════════════════════════════════════════════════════════════════════════

# class CelebAMaleDataset(Dataset):
#     """
#     CelebA dataset returning:
#         img, label (Male), bias1 (Wearing_Lipstick), bias2 (Heavy_Makeup), image_id
#     Uses WILDS official splits.
#     """
#     SPLIT_ID = {"train": 0, "val": 1, "test": 2}

#     def __init__(self, df: pd.DataFrame, celeba_dir: str,
#                  split: str, transform=None):
#         sid = self.SPLIT_ID[split]
#         sub = df[df["split"] == sid].reset_index(drop=True)

#         self.celeba_dir  = celeba_dir
#         self.transform   = transform
#         self.image_ids   = sub["image_id"].values
#         self.labels      = sub["Male"].values.astype(np.int64)
#         self.bias_lip    = sub["Wearing_Lipstick"].values.astype(np.int64)
#         self.bias_makeup = sub["Heavy_Makeup"].values.astype(np.int64)

#         n = len(self.labels)
#         logging.info(
#             f"  [{split.upper():5s}]  n={n:,}  "
#             f"Male={self.labels.sum():,}  "
#             f"Female={(self.labels==0).sum():,}  "
#             f"Lipstick={self.bias_lip.sum():,}  "
#             f"Makeup={self.bias_makeup.sum():,}"
#         )

#     def __len__(self):
#         return len(self.labels)

#     def __getitem__(self, idx):
#         img_path = os.path.join(
#             self.celeba_dir, "img_align_celeba", self.image_ids[idx]
#         )
#         img = Image.open(img_path).convert("RGB")
#         if self.transform:
#             img = self.transform(img)
#         return (
#             img,
#             int(self.labels[idx]),
#             int(self.bias_lip[idx]),
#             int(self.bias_makeup[idx]),
#         )


# def build_dataloaders(celeba_dir: str, opt):
#     """
#     Build train / val / test DataLoaders using WILDS official splits.
#     Same transforms as GMBM's celeba_org.py.
#     """
#     df = _build_split_df(celeba_dir)

#     transform_train = transforms.Compose([
#         transforms.Resize((opt.precrop, opt.precrop)),
#         transforms.RandomCrop(opt.crop),
#         transforms.RandomHorizontalFlip(),
#         transforms.ToTensor(),
#         transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
#     ])
#     transform_eval = transforms.Compose([
#         transforms.Resize((opt.crop, opt.crop)),
#         transforms.ToTensor(),
#         transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
#     ])

#     logging.info("Dataset split statistics:")
#     train_ds = CelebAMaleDataset(df, celeba_dir, "train", transform_train)
#     val_ds   = CelebAMaleDataset(df, celeba_dir, "val",   transform_eval)
#     test_ds  = CelebAMaleDataset(df, celeba_dir, "test",  transform_eval)

#     kw = dict(num_workers=opt.num_workers, pin_memory=True)
#     train_loader = DataLoader(train_ds, batch_size=opt.bs, shuffle=True,
#                               drop_last=True, **kw)
#     val_loader   = DataLoader(val_ds,   batch_size=opt.bs, shuffle=False, **kw)
#     test_loader  = DataLoader(test_ds,  batch_size=opt.bs, shuffle=False, **kw)

#     return train_loader, val_loader, test_loader


# # ══════════════════════════════════════════════════════════════════════════════
# # 2.  CLI
# # ══════════════════════════════════════════════════════════════════════════════

# def parse_option():
#     p = argparse.ArgumentParser(
#         description="SVD+Cosine Debiasing — CelebA Male Classification"
#     )
#     p.add_argument("--exp_name",   type=str,   default="test")
#     p.add_argument("--gpu",        type=int,   default=0)
#     p.add_argument("--seed",       type=int,   default=1)
#     p.add_argument("--print_freq", type=int,   default=300)
#     p.add_argument("--save_freq",  type=int,   default=200)
#     # Data
#     p.add_argument("--data_dir",   type=str,   default="./data/celeba_wilds",
#                    help="Root folder where WILDS will download CelebA")
#     p.add_argument("--download_only", action="store_true",
#                    help="Download dataset then exit")
#     p.add_argument("--precrop",    type=int,   default=256)
#     p.add_argument("--crop",       type=int,   default=224)
#     # Training
#     p.add_argument("--epochs",     type=int,   default=20)
#     p.add_argument("--bs",         type=int,   default=128)
#     p.add_argument("--lr",         type=float, default=1e-3)
#     p.add_argument("--weight_decay", type=float, default=1e-4)
#     p.add_argument("--num_workers",type=int,   default=4)
#     p.add_argument("--decay_epochs", type=int, nargs="+", default=None,
#                    help="LR decay epochs (default: [epochs//3, epochs*2//3])")
#     # SVD
#     p.add_argument("--tau",          type=float, default=0.12)
#     p.add_argument("--decay_factor", type=float, default=0.96)
#     # Cosine
#     p.add_argument("--tau_cos",    type=float, default=0.1)
#     p.add_argument("--learn_tau",  action="store_true")

#     opt = p.parse_args()
#     os.environ["CUDA_VISIBLE_DEVICES"] = str(opt.gpu)

#     if opt.decay_epochs is None:
#         opt.decay_epochs = [opt.epochs // 3, opt.epochs * 2 // 3]

#     return opt


# # ══════════════════════════════════════════════════════════════════════════════
# # 3.  Model: ResNet18 + CosineClassifier
# #     Identical structure to digest's train_svd_cosine_celeba.py
# # ══════════════════════════════════════════════════════════════════════════════

# class CosineClassifier(nn.Module):
#     """logit_y = cos(W_y, z) / τ  — replaces nn.Linear(512, 2)"""

#     def __init__(self, in_features: int, num_classes: int,
#                  tau: float = 0.1, learn_tau: bool = False):
#         super().__init__()
#         self.weight = nn.Parameter(torch.empty(num_classes, in_features))
#         nn.init.xavier_uniform_(self.weight)
#         if learn_tau:
#             self.log_tau   = nn.Parameter(torch.tensor(float(np.log(tau))))
#             self.learn_tau = True
#         else:
#             self.register_buffer("tau_val", torch.tensor(tau))
#             self.learn_tau = False

#     @property
#     def tau(self):
#         if self.learn_tau:
#             return torch.clamp(self.log_tau.exp(), min=1e-3, max=10.0)
#         return self.tau_val

#     def forward(self, z):
#         W_n = F.normalize(self.weight, p=2, dim=1)
#         z_n = F.normalize(z,           p=2, dim=1)
#         return (z_n @ W_n.T) / self.tau


# class ResNet18Cosine(nn.Module):
#     """
#     Identical extractor to GMBM's ResNet18 (models/resnet.py).
#     Only nn.Linear(512, num_classes) replaced by CosineClassifier.
#     forward() returns (logits, out) — same signature as GMBM's ResNet18.
#     """

#     def __init__(self, num_classes: int = 2, pretrained: bool = True,
#                  tau: float = 0.1, learn_tau: bool = False):
#         super().__init__()
#         base     = resnet18(pretrained=pretrained)
#         modules  = list(base.children())[:-1]
#         self.extractor   = nn.Sequential(*modules)
#         self.embed_size  = 512
#         self.num_classes = num_classes
#         self.fc = CosineClassifier(self.embed_size, num_classes,
#                                    tau=tau, learn_tau=learn_tau)
#         logging.info(
#             f"ResNet18Cosine — num_classes={num_classes} pretrained={pretrained} "
#             f"tau_cos={tau} learn_tau={learn_tau}"
#         )

#     def forward(self, x):
#         out = self.extractor(x).squeeze(-1).squeeze(-1)   # (B, 512)
#         out.requires_grad_(True)
#         logits = self.fc(out)
#         return logits, out


# # ══════════════════════════════════════════════════════════════════════════════
# # 4.  SVD Suppression
# # ══════════════════════════════════════════════════════════════════════════════

# @torch.no_grad()
# def svd_suppress(fc_weight: torch.Tensor, Z: torch.Tensor,
#                  tau: float, decay_factor: float) -> int:
#     Z_np = Z.float().cpu().numpy()
#     Z_c  = Z_np - Z_np.mean(axis=0, keepdims=True)
#     _, S, Vt    = np.linalg.svd(Z_c, full_matrices=False)
#     V           = Vt.T
#     n_dirs      = max(1, int(np.ceil(tau * len(S))))
#     top_idx     = np.argsort(S)[::-1][:n_dirs]
#     bias_scores = np.linalg.norm(V[:, top_idx], axis=1)
#     threshold   = np.percentile(bias_scores, 100.0 * (1.0 - tau))
#     high_bias   = np.where(bias_scores >= threshold)[0]
#     fc_weight[:, high_bias] *= decay_factor
#     return int(len(high_bias))


# # ══════════════════════════════════════════════════════════════════════════════
# # 5.  Training loop
# # ══════════════════════════════════════════════════════════════════════════════

# def train(train_loader, model, criterion, optimizer, opt):
#     model.train()
#     avg_loss     = AverageMeter()
#     n_suppressed = AverageMeter()

#     for images, labels, biases, biases2 in train_loader:
#         optimizer.zero_grad()
#         images = images.cuda()
#         labels = torch.as_tensor(labels, dtype=torch.long, device="cuda")
#         bsz    = labels.shape[0]

#         logits, features = model(images)
#         loss = criterion(logits, labels)
#         loss.backward()
#         optimizer.step()

#         # SVD suppression (post gradient step)
#         n_sup = svd_suppress(
#             model.fc.weight.data, features.detach(),
#             tau=opt.tau, decay_factor=opt.decay_factor
#         )
#         avg_loss.update(loss.item(), bsz)
#         n_suppressed.update(n_sup, 1)

#     return avg_loss.avg, n_suppressed.avg


# # ══════════════════════════════════════════════════════════════════════════════
# # 6.  Validation — exact GMBM protocol for CelebA
# # ══════════════════════════════════════════════════════════════════════════════

# def validate(val_loader, model):
#     """
#     Returns (top1_acc, acc_matrix_bias1, acc_matrix_bias2).
#     Identical to GMBM's validate() in celeba/train_celeba_org.py.

#     MultiDimAverageMeter(dims=(2,2)).get_mean() returns the full 2×2 matrix.
#     GMBM terminology:
#       acc_skew  = diagonal (label==bias)  → BIAS-ALIGNED accuracy
#       acc_align = off-diagonal            → BIAS-CONFLICTING accuracy
#     """
#     model.eval()
#     top1   = AverageMeter()
#     meter1 = MultiDimAverageMeter(dims=(2, 2))
#     meter2 = MultiDimAverageMeter(dims=(2, 2))

#     with torch.no_grad():
#         for images, labels, biases, biases2 in val_loader:
#             images  = images.cuda()
#             labels  = torch.as_tensor(labels,  dtype=torch.long, device="cuda")
#             biases  = torch.as_tensor(biases,  dtype=torch.long, device="cuda")
#             biases2 = torch.as_tensor(biases2, dtype=torch.long)
#             bsz     = labels.shape[0]

#             output, _ = model(images)
#             preds     = output.argmax(dim=1)

#             (acc1,) = accuracy(output, labels, topk=(1,))
#             top1.update(acc1[0], bsz)

#             corrects = (preds == labels).long()
#             meter1.add(corrects.cpu(),
#                        torch.stack([labels.cpu(), biases.cpu()], dim=1))
#             meter2.add(corrects.cpu(),
#                        torch.stack([labels.cpu(), biases2.cpu()], dim=1))

#     return top1.avg, meter1.get_mean(), meter2.get_mean()


# # ══════════════════════════════════════════════════════════════════════════════
# # 7.  Full evaluation — all metrics including MABA and SBA
# # ══════════════════════════════════════════════════════════════════════════════

# @torch.no_grad()
# def full_evaluate(model, train_loader, eval_loader, device, split_name="test"):
#     """
#     Computes all metrics for a given split:
#       • Overall accuracy
#       • Per-group accuracy (4 cells × 2 bias attrs)
#       • Unbiased acc (mean of 4 cells) for each bias attr
#       • Bias-aligned acc (diagonal) and bias-conflicting acc (off-diagonal)
#       • MABA: base (avg + var), weighted (avg + var), min-group
#       • SBA
#     """
#     model.eval()

#     # ── Collect train attributes (for MABA train-distribution baseline) ──
#     tr_labels, tr_b1, tr_b2 = [], [], []
#     for _, lbl, b1, b2 in train_loader:
#         tr_labels.extend(np.asarray(lbl))
#         tr_b1.extend(np.asarray(b1))
#         tr_b2.extend(np.asarray(b2))
#     tr_labels = np.array(tr_labels, dtype=np.int64)
#     tr_b1     = np.array(tr_b1,     dtype=np.int64)
#     tr_b2     = np.array(tr_b2,     dtype=np.int64)

#     # ── Collect eval predictions ─────────────────────────────────────────
#     ev_preds, ev_labels, ev_b1, ev_b2 = [], [], [], []
#     for images, labels, b1, b2 in eval_loader:
#         images = images.to(device)
#         logits, _ = model(images)
#         preds = logits.argmax(dim=1).cpu().numpy()
#         ev_preds.extend(preds)
#         ev_labels.extend(np.asarray(labels))
#         ev_b1.extend(np.asarray(b1))
#         ev_b2.extend(np.asarray(b2))

#     preds  = np.array(ev_preds,  dtype=np.int64)
#     labels = np.array(ev_labels, dtype=np.int64)
#     b1     = np.array(ev_b1,     dtype=np.int64)
#     b2     = np.array(ev_b2,     dtype=np.int64)

#     overall = float((preds == labels).mean() * 100)

#     # ── Per-cell breakdown via MultiDimAverageMeter ───────────────────────
#     meter1 = MultiDimAverageMeter(dims=(2, 2))
#     meter2 = MultiDimAverageMeter(dims=(2, 2))
#     correct_arr = torch.tensor((preds == labels).astype(np.int64))
#     labels_t = torch.tensor(labels)
#     b1_t     = torch.tensor(b1)
#     b2_t     = torch.tensor(b2)
#     meter1.add(correct_arr, torch.stack([labels_t, b1_t], dim=1))
#     meter2.add(correct_arr, torch.stack([labels_t, b2_t], dim=1))
#     acc_mat1 = meter1.get_mean()
#     acc_mat2 = meter2.get_mean()

#     # GMBM-style naming
#     eye_tsr = torch.eye(2)
#     acc_skew1  = acc_mat1[eye_tsr > 0.0].mean().item() * 100   # bias-aligned
#     acc_align1 = acc_mat1[eye_tsr == 0.0].mean().item() * 100  # bias-conflicting
#     acc_skew2  = acc_mat2[eye_tsr > 0.0].mean().item() * 100
#     acc_align2 = acc_mat2[eye_tsr == 0.0].mean().item() * 100
#     unbiased1  = acc_mat1.mean().item() * 100
#     unbiased2  = acc_mat2.mean().item() * 100

#     # ── Per-group breakdown (4 cells per bias attribute) ──────────────────
#     correct = (preds == labels)
#     group_accs = {}
#     for attr_name, attr in [("Wearing_Lipstick", b1), ("Heavy_Makeup", b2)]:
#         for lbl in [0, 1]:
#             for a in [0, 1]:
#                 mask = (labels == lbl) & (attr == a)
#                 n_   = int(mask.sum())
#                 acc_ = float(correct[mask].mean()) * 100 if n_ > 0 else float("nan")
#                 group_accs[f"{attr_name}/label{lbl}_attr{a}"] = {
#                     "acc": acc_, "n": n_
#                 }

#     # ── MABA (base) ───────────────────────────────────────────────────────
#     maba_avg, maba_var, n_grp = compute_maba(
#         preds, tr_labels, tr_b1, tr_b2, labels, b1, b2)

#     # ── MABA (weighted) ───────────────────────────────────────────────────
#     maba_w_avg, maba_w_var = compute_maba_weighted(
#         preds, tr_labels, tr_b1, tr_b2, labels, b1, b2)

#     # ── MABA (threshold / min-support=5) ─────────────────────────────────
#     maba_t_avg, maba_t_var = compute_maba_threshold(
#         preds, tr_labels, tr_b1, tr_b2, labels, b1, b2, min_support=5)

#     # ── Worst-group (min over 4 cells × 2 attrs) ─────────────────────────
#     all_cell_accs = [v["acc"] for v in group_accs.values()
#                      if not np.isnan(v["acc"])]
#     worst_group = float(min(all_cell_accs)) if all_cell_accs else float("nan")

#     # ── SBA ───────────────────────────────────────────────────────────────
#     sba, _ = compute_sba(preds, labels, b1, b2)

#     return {
#         "split":           split_name,
#         "overall_acc":     overall,
#         "worst_group_acc": worst_group,
#         # Bias-1 (Wearing_Lipstick)
#         "unbiased_acc_1":  unbiased1,
#         "acc_skew1":       acc_skew1,
#         "acc_align1":      acc_align1,
#         # Bias-2 (Heavy_Makeup)
#         "unbiased_acc_2":  unbiased2,
#         "acc_skew2":       acc_skew2,
#         "acc_align2":      acc_align2,
#         # Per-group cells
#         "group_accs":      group_accs,
#         # MABA (base)
#         "maba_avg":        maba_avg,
#         "maba_var":        maba_var,
#         "maba_n_groups":   n_grp,
#         # MABA (weighted)
#         "maba_weighted_avg": maba_w_avg,
#         "maba_weighted_var": float(maba_w_var) if not np.isnan(float(maba_w_var)) else None,
#         # MABA (min / threshold, min_support=5)
#         "maba_min_avg":    maba_t_avg,
#         "maba_min_var":    maba_t_var,
#         # SBA
#         "sba":             sba,
#     }


# # ══════════════════════════════════════════════════════════════════════════════
# # 8.  JSON save helper
# # ══════════════════════════════════════════════════════════════════════════════

# def save_json(obj, path: str):
#     Path(path).parent.mkdir(parents=True, exist_ok=True)

#     def _serial(x):
#         if isinstance(x, (np.floating, float)):
#             return None if np.isnan(x) else float(x)
#         if isinstance(x, (np.integer, int)):
#             return int(x)
#         if isinstance(x, np.ndarray):
#             return x.tolist()
#         return str(x)

#     with open(path, "w") as f:
#         json.dump(obj, f, indent=2, default=_serial)
#     logging.info(f"  [JSON] Saved → {path}")


# # ══════════════════════════════════════════════════════════════════════════════
# # 9.  main()
# # ══════════════════════════════════════════════════════════════════════════════

# def main():
#     opt = parse_option()

#     exp_name = (
#         f"svd-cosine-celeba_org-{opt.exp_name}"
#         f"-lr{opt.lr}-bs{opt.bs}-seed{opt.seed}"
#         f"-tau{opt.tau}-decay{opt.decay_factor}-taucos{opt.tau_cos}"
#     )
#     opt.exp_name = exp_name

#     output_dir = f"Results-svd-cosine-celeba/{exp_name}"
#     save_path  = Path(output_dir)
#     save_path.mkdir(parents=True, exist_ok=True)
#     (save_path / "checkpoints").mkdir(parents=True, exist_ok=True)
#     (save_path / "metrics"    ).mkdir(parents=True, exist_ok=True)

#     set_logging(exp_name, "INFO", str(save_path))
#     set_seed(opt.seed)
#     logging.info(f"save_path: {save_path}")
#     logging.info(
#         f"Method: SVD+Cosine | "
#         f"tau={opt.tau} decay={opt.decay_factor} tau_cos={opt.tau_cos}"
#     )
#     logging.info(f"LR decay epochs: {opt.decay_epochs}")

#     np.set_printoptions(precision=3)
#     torch.set_printoptions(precision=3)

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     # ── Download CelebA via WILDS ─────────────────────────────────────────
#     celeba_dir = download_celeba_wilds(opt.data_dir)

#     if opt.download_only:
#         logging.info("Download complete. Exiting (--download_only).")
#         return

#     # ── DataLoaders (WILDS official train / val / test splits) ───────────
#     train_loader, val_loader, test_loader = build_dataloaders(celeba_dir, opt)

#     # ── Model ─────────────────────────────────────────────────────────────
#     model = ResNet18Cosine(
#         num_classes=2, pretrained=True,
#         tau=opt.tau_cos, learn_tau=opt.learn_tau
#     ).to(device)

#     criterion = nn.CrossEntropyLoss()
#     optimizer = optim.Adam(model.parameters(),
#                            lr=opt.lr, weight_decay=opt.weight_decay)
#     scheduler = optim.lr_scheduler.MultiStepLR(
#         optimizer, milestones=opt.decay_epochs, gamma=0.1
#     )

#     # ── Training ──────────────────────────────────────────────────────────
#     # Best-model tracking: best_val (by unbiased acc-1), best_test
#     best_accs   = {"val": 0.0, "test": 0.0}
#     best_epochs = {"val": 0,   "test": 0}
#     best_wts    = {"val": None, "test": None}
#     all_epoch_recs = []
#     start_time = time.time()
#     eye_tsr    = torch.eye(2)

#     for epoch in range(1, opt.epochs + 1):
#         logging.info(
#             f"\n{'═'*70}\n"
#             f"EPOCH {epoch}/{opt.epochs}  |  LR = {scheduler.get_last_lr()[0]:.2e}"
#         )

#         avg_loss, n_sup_avg = train(train_loader, model, criterion, optimizer, opt)
#         logging.info(
#             f"  Train | Loss: {avg_loss:.4f}  "
#             f"AvgSuppressedDims/batch: {n_sup_avg:.1f}  "
#             f"tau_cos: {model.fc.tau.item():.4f}"
#         )
#         scheduler.step()

#         stats = {"epoch": epoch}

#         for key, loader in [("val", val_loader), ("test", test_loader)]:
#             top1_acc, acc_ub1, acc_ub2 = validate(loader, model)

#             ub1    = torch.mean(acc_ub1).item() * 100
#             ub2    = torch.mean(acc_ub2).item() * 100
#             skew1  = acc_ub1[eye_tsr > 0.0].mean().item() * 100
#             align1 = acc_ub1[eye_tsr == 0.0].mean().item() * 100
#             skew2  = acc_ub2[eye_tsr > 0.0].mean().item() * 100
#             align2 = acc_ub2[eye_tsr == 0.0].mean().item() * 100

#             stats[f"{key}/top1_acc"]      = top1_acc.item()
#             stats[f"{key}/unbiased_acc1"] = ub1
#             stats[f"{key}/unbiased_acc2"] = ub2
#             stats[f"{key}/acc_skew1"]     = skew1
#             stats[f"{key}/acc_align1"]    = align1
#             stats[f"{key}/acc_skew2"]     = skew2
#             stats[f"{key}/acc_align2"]    = align2

#             logging.info(
#                 f"  [{key.upper()}] "
#                 f"top1={top1_acc.item():.2f}%  "
#                 f"unbiased1={ub1:.2f}%  unbiased2={ub2:.2f}%  "
#                 f"skew1={skew1:.2f}%  align1={align1:.2f}%"
#             )

#             # Best-model tracking (by unbiased acc-1)
#             if ub1 > best_accs[key]:
#                 best_accs[key]   = ub1
#                 best_epochs[key] = epoch
#                 best_wts[key]    = deepcopy(model.state_dict())
#                 save_model(
#                     model, optimizer, opt, epoch,
#                     str(save_path / "checkpoints" / f"best_{key}.pth")
#                 )
#                 logging.info(
#                     f"  ★ New best {key} unbiased acc-1: {ub1:.3f}% @ epoch {epoch}"
#                 )

#         all_epoch_recs.append(stats)
#         elapsed = str(datetime.timedelta(seconds=int(time.time() - start_time)))
#         logging.info(f"  Elapsed: {elapsed}")

#     # ── Final comprehensive evaluation ────────────────────────────────────
#     logging.info(f"\n{'═'*70}")
#     logging.info(f"FINAL EVALUATION  |  Loading best_val model (epoch {best_epochs['val']})")

#     if best_wts["val"] is not None:
#         model.load_state_dict(best_wts["val"])

#     final_results = {}
#     for split_name, loader in [("val", val_loader), ("test", test_loader)]:
#         res = full_evaluate(model, train_loader, loader, device, split_name)
#         final_results[split_name] = res

#         logging.info(f"\n{'─'*70}")
#         logging.info(f"[FINAL] {split_name.upper()}")
#         logging.info(f"  Overall Acc          : {res['overall_acc']:.4f}%")
#         logging.info(f"  Worst-Group Acc      : {res['worst_group_acc']:.4f}%")
#         logging.info(f"  --- Bias-1 (Wearing_Lipstick) ---")
#         logging.info(f"  Unbiased Acc         : {res['unbiased_acc_1']:.4f}%")
#         logging.info(f"  Bias-Aligned (skew)  : {res['acc_skew1']:.4f}%")
#         logging.info(f"  Bias-Conflicting     : {res['acc_align1']:.4f}%")
#         logging.info(f"  --- Bias-2 (Heavy_Makeup) ---")
#         logging.info(f"  Unbiased Acc         : {res['unbiased_acc_2']:.4f}%")
#         logging.info(f"  Bias-Aligned (skew)  : {res['acc_skew2']:.4f}%")
#         logging.info(f"  Bias-Conflicting     : {res['acc_align2']:.4f}%")
#         logging.info(f"  --- Per-Group Cells ---")
#         for gk, gv in res["group_accs"].items():
#             acc_s = f"{gv['acc']:.4f}%" if not np.isnan(gv["acc"]) else "N/A"
#             logging.info(f"    {gk:<50s}: {acc_s}  (n={gv['n']:,})")
#         logging.info(f"  --- MABA ---")
#         logging.info(f"  MABA base    : avg={res['maba_avg']:.4f}  var={res['maba_var']:.4f}  n={res['maba_n_groups']}")
#         logging.info(f"  MABA weighted: avg={res['maba_weighted_avg']:.4f}")
#         logging.info(f"  MABA min(t=5): avg={res['maba_min_avg']:.4f}  var={res['maba_min_var']:.4f}")
#         logging.info(f"  SBA          : {res['sba']:.4f}")
#         logging.info(f"{'─'*70}")

#     # ── Save JSON metrics ─────────────────────────────────────────────────
#     # 1. Per-epoch metrics
#     save_json(all_epoch_recs, str(save_path / "metrics" / "epoch_metrics.json"))

#     # 2. Final summary (val + test, all MABA variants and SBA)
#     def _make_split_summary(res: dict) -> dict:
#         return {
#             "overall_acc":     res["overall_acc"],
#             "worst_group_acc": res["worst_group_acc"],
#             # Bias-1
#             "Wearing_Lipstick": {
#                 "unbiased_acc":      res["unbiased_acc_1"],
#                 "bias_aligned_acc":  res["acc_skew1"],
#                 "bias_conflicting_acc": res["acc_align1"],
#             },
#             # Bias-2
#             "Heavy_Makeup": {
#                 "unbiased_acc":      res["unbiased_acc_2"],
#                 "bias_aligned_acc":  res["acc_skew2"],
#                 "bias_conflicting_acc": res["acc_align2"],
#             },
#             # Per-group cells
#             "group_accs": {
#                 k: {"acc": v["acc"], "n": v["n"]}
#                 for k, v in res["group_accs"].items()
#             },
#             # MABA
#             "maba": {
#                 "base": {
#                     "avg": res["maba_avg"],
#                     "var": res["maba_var"],
#                     "n_groups": res["maba_n_groups"],
#                 },
#                 "weighted": {
#                     "avg": res["maba_weighted_avg"],
#                     "var": res["maba_weighted_var"],
#                 },
#                 "min": {          # min-group / threshold (min_support=5)
#                     "avg": res["maba_min_avg"],
#                     "var": res["maba_min_var"],
#                 },
#             },
#             # SBA
#             "sba": res["sba"],
#         }

#     summary = {
#         "model":      "ResNet18_SVD_CosineClassifier",
#         "task":       "Male_Classification_CelebA_WILDS",
#         "best_epoch_val": best_epochs["val"],
#         "args": vars(opt),
#         "val":  _make_split_summary(final_results["val"]),
#         "test": _make_split_summary(final_results["test"]),
#     }
#     save_json(summary, str(save_path / "metrics" / "final_summary.json"))

#     # ── Save last checkpoint ──────────────────────────────────────────────
#     save_model(model, optimizer, opt, opt.epochs,
#                str(save_path / "checkpoints" / "last.pth"))

#     total_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
#     logging.info(f"Total training time: {total_time}")
#     logging.info(f"All results saved to: {save_path}")


# if __name__ == "__main__":
#     main()




"""
=============================================================================
 train_svd_cosine_celeba.py
 SVD Neuron Suppression + Cosine Similarity Classifier
 for CelebA — Male Classification with Two Bias Attributes

 Target  : Male  (0 = Female, 1 = Male)
 Bias 1  : Wearing_Lipstick
 Bias 2  : Heavy_Makeup

 Exact GMBM evaluation protocol (celeba/train_celeba_org.py):
   • Same ResNet18Cosine backbone (identical extractor to GMBM's ResNet18,
     only the final nn.Linear(512,2) head replaced by CosineClassifier)
   • Same data splits / loaders from celeba_org.py (70/30 train/test)
   • Same MultiDimAverageMeter(dims=(2,2)) → get_mean() for per-cell accs
   • Same best-model tracking: test1, test2
   • Same GMBM acc terminology:
       acc_skew  = acc on diagonal cells (label == bias) → BIAS-ALIGNED
       acc_align = acc on off-diagonal   (label != bias) → BIAS-CONFLICTING
   • MABA (base / weighted / threshold), SBA fully reported at the end

 CelebA is downloaded automatically via the WILDS library.
 WILDS saves the dataset under --data_dir (default: ./data/celeba_wilds).
 After download the script resolves the correct img_align_celeba/ and
 list_attr_celeba.txt paths so celeba_org.py works unchanged.

 Usage:
   python train_svd_cosine_celeba.py \
       --data_dir ./data/celeba_wilds \
       --epochs 20 --bs 128 --lr 1e-3 \
       --tau 0.12 --decay_factor 0.96 --tau_cos 0.1 \
       --seed 1 --exp_name run1

 Output: Results-svd-cosine-celeba/<exp_name>/
=============================================================================
"""

"""
=============================================================================
 train_svd_cosine_celeba.py
 SVD Neuron Suppression + Cosine Similarity Classifier
 for CelebA — Male Classification with Two Bias Attributes

 Target  : Male  (0 = Female, 1 = Male)
 Bias 1  : Wearing_Lipstick
 Bias 2  : Heavy_Makeup

 Exact GMBM evaluation protocol (celeba/train_celeba_org.py):
   • Same ResNet18Cosine backbone (identical extractor to GMBM's ResNet18,
     only the final nn.Linear(512,2) head replaced by CosineClassifier)
   • Same data splits / loaders from celeba_org.py (70/30 train/test)
   • Same MultiDimAverageMeter(dims=(2,2)) → get_mean() for per-cell accs
   • Same best-model tracking: test1, test2
   • Same GMBM acc terminology:
       acc_skew  = acc on diagonal cells (label == bias) → BIAS-ALIGNED
       acc_align = acc on off-diagonal   (label != bias) → BIAS-CONFLICTING
   • MABA (base / weighted / threshold), SBA fully reported at the end

 CelebA is downloaded automatically via the WILDS library.
 WILDS saves the dataset under --data_dir (default: ./data/celeba_wilds).
 After download the script resolves the correct img_align_celeba/ and
 list_attr_celeba.txt paths so celeba_org.py works unchanged.

 Usage:
   python train_svd_cosine_celeba.py \
       --data_dir ./data/celeba_wilds \
       --epochs 20 --bs 128 --lr 1e-3 \
       --tau 0.12 --decay_factor 0.93 --tau_cos 0.1 \
       --seed 1 --exp_name run2

 Output: Results-svd-cosine-celeba/<exp_name>/
=============================================================================
"""

import argparse
import datetime
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torchvision.models import resnet18

# ── repo-root on sys.path so `data.*`, `utils.*`, `datasets.*` all resolve ──
_REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_REPO_ROOT))

from data.celeba_org import get_dataloaders
from utils.logging import set_logging
from utils.utils import (
    AverageMeter,
    MultiDimAverageMeter,
    accuracy,
    compute_maba,
    compute_maba_weighted,
    compute_maba_threshold,
    compute_sba,
    load_model,
    pretty_dict,
    save_model,
    set_seed,
)


# ══════════════════════════════════════════════════════════════════════════════
# 0.  CelebA auto-download via WILDS
# ══════════════════════════════════════════════════════════════════════════════

def download_celeba_wilds(wilds_root: str):
    """
    Download CelebA through WILDS if not already present.
    Returns (img_dir, attr_csv_path) pointing to the raw image folder and
    the attribute file that celeba_org.get_dataloaders() expects.
    """
    try:
        from wilds import get_dataset
    except ImportError:
        raise ImportError(
            "WILDS is not installed. Install it with:  pip install wilds"
        )

    wilds_root = Path(wilds_root)
    wilds_root.mkdir(parents=True, exist_ok=True)

    logging.info(f"[WILDS] Downloading / verifying CelebA under {wilds_root} …")
    dataset = get_dataset(dataset="celebA", root_dir=str(wilds_root), download=True)

    # WILDS stores CelebA at  <root>/celebA_v1.0/
    celeba_root = wilds_root / "celebA_v1.0"

    img_dir  = celeba_root / "img_align_celeba"

    if not img_dir.is_dir():
        raise FileNotFoundError(
            f"Expected CelebA images at {img_dir} — WILDS download may have failed."
        )

    # WILDS downloads list_attr_celeba.csv; older manual downloads use .txt.
    # celeba_org.get_dataloaders() reads with sep=r"\s+", skiprows=1 (space-sep .txt).
    # If only .csv exists we convert it once to the expected .txt format.
    attr_txt = celeba_root / "list_attr_celeba.txt"
    attr_csv_path = celeba_root / "list_attr_celeba.csv"

    if not attr_txt.is_file():
        if attr_csv_path.is_file():
            logging.info(
                "[WILDS] list_attr_celeba.txt not found; "
                "converting list_attr_celeba.csv -> list_attr_celeba.txt"
            )
            import pandas as pd
            df = pd.read_csv(str(attr_csv_path))
            n = len(df)
            cols = list(df.columns)
            img_col   = cols[0]
            attr_cols = cols[1:]
            with open(str(attr_txt), "w") as fh:
                fh.write(f"{n}\n")
                fh.write(" ".join([img_col] + attr_cols) + "\n")
                for _, row in df.iterrows():
                    vals = [str(row[img_col])] + [str(int(row[c])) for c in attr_cols]
                    fh.write(" ".join(vals) + "\n")
            logging.info(f"[WILDS] Written {attr_txt}  ({n} rows)")
        else:
            raise FileNotFoundError(
                f"Neither list_attr_celeba.txt nor list_attr_celeba.csv found "
                f"under {celeba_root} — WILDS download may have failed."
            )

    logging.info(f"[WILDS] CelebA ready:  images={img_dir}  attrs={attr_txt}")
    return str(img_dir), str(attr_txt)


# ══════════════════════════════════════════════════════════════════════════════
# 1.  CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_option():
    p = argparse.ArgumentParser(
        description="SVD+Cosine Debiasing — CelebA Male Classification"
    )
    p.add_argument("--exp_name",   type=str,   default="test")
    p.add_argument("--gpu",        type=int,   default=0)
    p.add_argument("--seed",       type=int,   default=1)
    p.add_argument("--print_freq", type=int,   default=300)
    p.add_argument("--save_freq",  type=int,   default=200)
    # Data — WILDS download root (auto-resolves img_dir and csv_path)
    p.add_argument("--data_dir", type=str,
                   default="./data/celeba_wilds",
                   help="Root folder where WILDS will download CelebA")
    # Override auto-resolved paths if you already have the files
    p.add_argument("--img_dir",  type=str, default=None,
                   help="Direct path to img_align_celeba/ (skips WILDS download)")
    p.add_argument("--csv_path", type=str, default=None,
                   help="Direct path to list_attr_celeba.txt (skips WILDS download)")
    p.add_argument("--precrop",  type=int,   default=256)
    p.add_argument("--crop",     type=int,   default=224)
    p.add_argument("--split",    type=float, default=0.7,
                   help="Train fraction for 70/30 split")
    # Training — same defaults as GMBM
    p.add_argument("--epochs", type=int,   default=20)
    p.add_argument("--bs",     type=int,   default=128)
    p.add_argument("--lr",     type=float, default=1e-3)
    p.add_argument("--num_workers", type=int, default=4)
    # SVD
    p.add_argument("--tau",          type=float, default=0.12)
    p.add_argument("--decay_factor", type=float, default=0.93)
    p.add_argument("--decay_epochs", type=int,   nargs="+", default=[7, 14],
                   help="Epochs at which LR is multiplied by 0.1")
    # Cosine
    p.add_argument("--tau_cos",   type=float, default=0.1)
    p.add_argument("--learn_tau", action="store_true")

    opt = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(opt.gpu)
    return opt


# ══════════════════════════════════════════════════════════════════════════════
# 2.  Model: ResNet18 + CosineClassifier
# ══════════════════════════════════════════════════════════════════════════════

class CosineClassifier(nn.Module):
    """logit_y = cos(W_y, z) / τ  — replaces nn.Linear(512, 2)"""

    def __init__(self, in_features: int, num_classes: int,
                 tau: float = 0.1, learn_tau: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        if learn_tau:
            self.log_tau   = nn.Parameter(torch.tensor(float(np.log(tau))))
            self.learn_tau = True
        else:
            self.register_buffer("tau_val", torch.tensor(tau))
            self.learn_tau = False

    @property
    def tau(self):
        if self.learn_tau:
            return torch.clamp(self.log_tau.exp(), min=1e-3, max=10.0)
        return self.tau_val

    def forward(self, z):
        W_n = F.normalize(self.weight, p=2, dim=1)
        z_n = F.normalize(z,           p=2, dim=1)
        return (z_n @ W_n.T) / self.tau


class ResNet18Cosine(nn.Module):
    """
    Identical extractor to GMBM's ResNet18 (models/resnet.py).
    Only the final nn.Linear(512, num_classes) is replaced by CosineClassifier.

    forward() returns (logits, out) — same signature as GMBM's ResNet18.
    'out' is the RAW 512-d feature vector (un-normalised).
    SVD suppression reads raw magnitudes from 'out'.
    CosineClassifier normalises internally.
    """

    def __init__(self, num_classes: int = 2, pretrained: bool = True,
                 tau: float = 0.1, learn_tau: bool = False):
        super().__init__()
        base      = resnet18(pretrained=pretrained)
        modules   = list(base.children())[:-1]
        self.extractor  = nn.Sequential(*modules)
        self.embed_size = 512
        self.num_classes = num_classes
        self.fc = CosineClassifier(self.embed_size, num_classes,
                                   tau=tau, learn_tau=learn_tau)
        print(f"ResNet18Cosine — num_classes={num_classes} pretrained={pretrained} "
              f"tau_cos={tau} learn_tau={learn_tau}")

    def forward(self, x):
        out = self.extractor(x).squeeze(-1).squeeze(-1)   # (B, 512)
        out.requires_grad_(True)
        logits = self.fc(out)
        return logits, out


# ══════════════════════════════════════════════════════════════════════════════
# 3.  SVD Suppression
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def svd_suppress(fc_weight: torch.Tensor, Z: torch.Tensor,
                 tau: float, decay_factor: float) -> int:
    Z_np = Z.float().cpu().numpy()
    Z_c  = Z_np - Z_np.mean(axis=0, keepdims=True)
    _, S, Vt    = np.linalg.svd(Z_c, full_matrices=False)
    V           = Vt.T
    n_dirs      = max(1, int(np.ceil(tau * len(S))))
    top_idx     = np.argsort(S)[::-1][:n_dirs]
    bias_scores = np.linalg.norm(V[:, top_idx], axis=1)
    threshold   = np.percentile(bias_scores, 100.0 * (1.0 - tau))
    high_bias   = np.where(bias_scores >= threshold)[0]
    fc_weight[:, high_bias] *= decay_factor
    return int(len(high_bias))


# ══════════════════════════════════════════════════════════════════════════════
# 4.  Training loop
# ══════════════════════════════════════════════════════════════════════════════

def train(train_loader, model, criterion, optimizer, opt):
    model.train()
    avg_loss     = AverageMeter()
    n_suppressed = AverageMeter()

    for images, labels, biases, biases2 in train_loader:
        optimizer.zero_grad()
        images = images.cuda()
        labels = labels.cuda()
        bsz    = labels.shape[0]

        logits, features = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        # SVD suppression (post gradient step)
        n_sup = svd_suppress(
            model.fc.weight.data, features.detach(),
            tau=opt.tau, decay_factor=opt.decay_factor
        )
        avg_loss.update(loss.item(), bsz)
        n_suppressed.update(n_sup, 1)

    return avg_loss.avg, n_suppressed.avg


# ══════════════════════════════════════════════════════════════════════════════
# 5.  Validation — exact GMBM protocol for CelebA
# ══════════════════════════════════════════════════════════════════════════════

def validate(val_loader, model):
    """
    Identical to GMBM's validate() in celeba/train_celeba_org.py.
    Returns (top1_acc, acc_matrix_bias1, acc_matrix_bias2)
    """
    model.eval()
    top1   = AverageMeter()
    meter1 = MultiDimAverageMeter(dims=(2, 2))
    meter2 = MultiDimAverageMeter(dims=(2, 2))
 
    with torch.no_grad():
        for images, labels, biases, biases2 in val_loader:
            images  = images.cuda()
            labels  = labels.cuda()
            biases  = biases.cuda()
            bsz     = labels.shape[0]
 
            output, _ = model(images)
            preds     = output.argmax(dim=1)
 
            (acc1,) = accuracy(output, labels, topk=(1,))
            top1.update(acc1[0], bsz)
 
            corrects = (preds == labels).long()
            meter1.add(corrects.cpu(),
                       torch.stack([labels.cpu(), biases.cpu()], dim=1))
            # FIX: was `biases2` (missing .cpu()), now `biases2.cpu()`
            meter2.add(corrects.cpu(),
                       torch.stack([labels.cpu(), biases2.cpu()], dim=1))
 
    return top1.avg, meter1.get_mean(), meter2.get_mean()


# ══════════════════════════════════════════════════════════════════════════════
# 6.  Full evaluation
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def full_evaluate(model, train_loader, eval_loader, device, split_name="test"):
    model.eval()

    # Collect train attributes
    tr_labels, tr_b1, tr_b2 = [], [], []
    for _, lbl, b1, b2 in train_loader:
        tr_labels.extend(lbl.numpy())
        tr_b1.extend(b1.numpy())
        tr_b2.extend(b2.numpy())
    tr_labels = np.array(tr_labels, dtype=np.int64)
    tr_b1     = np.array(tr_b1,     dtype=np.int64)
    tr_b2     = np.array(tr_b2,     dtype=np.int64)

    # Collect eval predictions
    ev_preds, ev_labels, ev_b1, ev_b2 = [], [], [], []
    for images, labels, b1, b2 in eval_loader:
        images  = images.to(device)
        logits, _ = model(images)
        preds = logits.argmax(dim=1).cpu().numpy()
        ev_preds.extend(preds)
        ev_labels.extend(labels.numpy())
        ev_b1.extend(b1.numpy())
        ev_b2.extend(b2.numpy())

    preds  = np.array(ev_preds,  dtype=np.int64)
    labels = np.array(ev_labels, dtype=np.int64)
    b1     = np.array(ev_b1,     dtype=np.int64)
    b2     = np.array(ev_b2,     dtype=np.int64)

    overall = float((preds == labels).mean() * 100)

    # Per-cell breakdown (2×2 grid per bias attribute)
    meter1 = MultiDimAverageMeter(dims=(2, 2))
    meter2 = MultiDimAverageMeter(dims=(2, 2))
    correct_arr = torch.tensor((preds == labels).astype(np.int64))
    labels_t = torch.tensor(labels);  b1_t = torch.tensor(b1);  b2_t = torch.tensor(b2)
    meter1.add(correct_arr, torch.stack([labels_t, b1_t], dim=1))
    meter2.add(correct_arr, torch.stack([labels_t, b2_t], dim=1))
    acc_mat1 = meter1.get_mean()
    acc_mat2 = meter2.get_mean()

    # GMBM-style skew/align naming
    eye_tsr = torch.eye(2)
    acc_skew1  = acc_mat1[eye_tsr > 0.0].mean().item() * 100   # bias-aligned
    acc_align1 = acc_mat1[eye_tsr == 0.0].mean().item() * 100  # bias-conflicting
    acc_skew2  = acc_mat2[eye_tsr > 0.0].mean().item() * 100
    acc_align2 = acc_mat2[eye_tsr == 0.0].mean().item() * 100
    unbiased1  = acc_mat1.mean().item() * 100
    unbiased2  = acc_mat2.mean().item() * 100

    # MABA
    maba_avg, maba_var, n_grp = compute_maba(
        preds, tr_labels, tr_b1, tr_b2, labels, b1, b2)
    maba_w_avg, _ = compute_maba_weighted(
        preds, tr_labels, tr_b1, tr_b2, labels, b1, b2)
    maba_t_avg, maba_t_var = compute_maba_threshold(
        preds, tr_labels, tr_b1, tr_b2, labels, b1, b2, min_support=5)
    # SBA
    sba, _ = compute_sba(preds, labels, b1, b2)

    return {
        "split":           split_name,
        "overall_acc":     overall,
        "unbiased1":       unbiased1,
        "unbiased2":       unbiased2,
        # GMBM naming: skew = bias-aligned, align = bias-conflicting
        "acc_skew1":       acc_skew1,
        "acc_align1":      acc_align1,
        "acc_skew2":       acc_skew2,
        "acc_align2":      acc_align2,
        "maba_avg":        maba_avg,
        "maba_var":        maba_var,
        "maba_n_groups":   n_grp,
        "maba_weighted":   maba_w_avg,
        "maba_thresh_avg": maba_t_avg,
        "maba_thresh_var": maba_t_var,
        "sba":             sba,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 7.  main()
# ══════════════════════════════════════════════════════════════════════════════

def main():
    opt = parse_option()

    exp_name = (
        f"svd-cosine-celeba_org-{opt.exp_name}"
        f"-lr{opt.lr}-bs{opt.bs}-seed{opt.seed}"
        f"-tau{opt.tau}-decay{opt.decay_factor}-taucos{opt.tau_cos}"
    )
    opt.exp_name = exp_name

    output_dir = f"Results-svd-cosine-celeba/{exp_name}"
    save_path  = Path(output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    (save_path / "checkpoints").mkdir(parents=True, exist_ok=True)

    set_logging(exp_name, "INFO", str(save_path))
    set_seed(opt.seed)
    logging.info(f"save_path: {save_path}")
    logging.info(
        f"Method: SVD+Cosine | "
        f"tau={opt.tau} decay={opt.decay_factor} tau_cos={opt.tau_cos}"
    )

    np.set_printoptions(precision=3)
    torch.set_printoptions(precision=3)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Resolve CelebA paths (WILDS download or manual override) ─────────
    if opt.img_dir is not None and opt.csv_path is not None:
        # User supplied explicit paths — skip WILDS download
        img_dir  = opt.img_dir
        csv_path = opt.csv_path
        logging.info(f"Using user-supplied CelebA paths: img_dir={img_dir}")
    else:
        # Auto-download via WILDS
        img_dir, csv_path = download_celeba_wilds(opt.data_dir)

    # ── Data — identical to GMBM celeba_org ──────────────────────────────
    train_loader, val_loaders_test = get_dataloaders(
        img_dir, csv_path,
        precrop=opt.precrop, crop=opt.crop,
        bs=opt.bs, nw=opt.num_workers,
        split=opt.split,
    )
    val_loaders = {"test": val_loaders_test}

    # ── Model ─────────────────────────────────────────────────────────────
    model = ResNet18Cosine(
        num_classes=2, pretrained=True,
        tau=opt.tau_cos, learn_tau=opt.learn_tau
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=opt.lr)

    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=opt.decay_epochs, gamma=0.1
    )
    logging.info(f"LR decay at epochs: {opt.decay_epochs}")

    # ── Training (same best tracking as GMBM) ────────────────────────────
    best_accs   = {"test1": 0.0, "test2": 0.0}
    best_epochs = {k: 0 for k in best_accs}
    best_stats  = {}
    start_time  = time.time()

    for epoch in range(1, opt.epochs + 1):
        logging.info(
            f"[{epoch}/{opt.epochs}] LR: {scheduler.get_last_lr()[0]:.6f}"
        )

        avg_loss, n_sup_avg = train(train_loader, model, criterion, optimizer, opt)
        logging.info(
            f"[{epoch}/{opt.epochs}] Loss: {avg_loss:.4f}  "
            f"AvgSuppressedDims: {n_sup_avg:.1f}  "
            f"tau_cos: {model.fc.tau.item():.4f}"
        )
        scheduler.step()

        stats = pretty_dict(epoch=epoch)
        eye_tsr = torch.eye(2)

        for key, val_loader in val_loaders.items():
            top1_acc, acc_ub1, acc_ub2 = validate(val_loader, model)

            stats[f"{key}/top1_acc"]       = top1_acc.item()
            stats[f"{key}1/acc_unbiased"]  = torch.mean(acc_ub1).item() * 100
            stats[f"{key}2/acc_unbiased"]  = torch.mean(acc_ub2).item() * 100
            # Bias-aligned (skew) and bias-conflicting (align) — GMBM naming
            stats[f"{key}1/acc_skew"]  = acc_ub1[eye_tsr > 0.0].mean().item() * 100
            stats[f"{key}1/acc_align"] = acc_ub1[eye_tsr == 0.0].mean().item() * 100
            stats[f"{key}2/acc_skew"]  = acc_ub2[eye_tsr > 0.0].mean().item() * 100
            stats[f"{key}2/acc_align"] = acc_ub2[eye_tsr == 0.0].mean().item() * 100

        logging.info(f"[{epoch}/{opt.epochs}] {stats}")

        for tag in best_accs:
            if stats[f"{tag}/acc_unbiased"] > best_accs[tag]:
                best_accs[tag]   = stats[f"{tag}/acc_unbiased"]
                best_epochs[tag] = epoch
                best_stats[tag]  = pretty_dict(
                    **{f"best_{tag}_{k}": v for k, v in stats.items()}
                )
                save_model(model, optimizer, opt, epoch,
                           str(save_path / "checkpoints" / f"best_{tag}.pth"))
            logging.info(
                f"[{epoch}/{opt.epochs}] best {tag}: "
                f"{best_accs[tag]:.3f}% @ epoch {best_epochs[tag]}  "
                f"stats: {best_stats.get(tag, {})}"
            )

        total_time = time.time() - start_time
        logging.info(
            f"Elapsed: {str(datetime.timedelta(seconds=int(total_time)))}"
        )

    # ── Final comprehensive evaluation ───────────────────────────────────
    logging.info(f"\n{'═'*70}")
    logging.info("FINAL EVALUATION — loading best_test1 model")

    best_ckpt = str(save_path / "checkpoints" / "best_test1.pth")
    if Path(best_ckpt).exists():
        model.load_state_dict(load_model(best_ckpt))

    for split_name, loader in val_loaders.items():
        res = full_evaluate(model, train_loader, loader, device, split_name)
        logging.info(f"\n{'─'*70}")
        logging.info(f"[FINAL] {split_name.upper()}")
        logging.info(f"  Overall Acc          : {res['overall_acc']:.4f}%")
        logging.info(f"  Unbiased Acc (bias1) : {res['unbiased1']:.4f}%")
        logging.info(f"  Unbiased Acc (bias2) : {res['unbiased2']:.4f}%")
        logging.info(
            f"  acc_skew1  (bias-aligned b1)     : {res['acc_skew1']:.4f}%"
        )
        logging.info(
            f"  acc_align1 (bias-conflicting b1) : {res['acc_align1']:.4f}%"
        )
        logging.info(
            f"  acc_skew2  (bias-aligned b2)     : {res['acc_skew2']:.4f}%"
        )
        logging.info(
            f"  acc_align2 (bias-conflicting b2) : {res['acc_align2']:.4f}%"
        )
        logging.info(f"  MABA (base)          : avg={res['maba_avg']:.4f}  "
                     f"var={res['maba_var']:.4f}  n={res['maba_n_groups']}")
        logging.info(f"  MABA (weighted avg)  : {res['maba_weighted']:.4f}")
        logging.info(f"  MABA (threshold=5)   : avg={res['maba_thresh_avg']:.4f}  "
                     f"var={res['maba_thresh_var']:.4f}")
        logging.info(f"  SBA                  : {res['sba']:.4f}")
        logging.info(f"{'─'*70}")

    total_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    logging.info(f"Total training time: {total_time}")

    save_model(model, optimizer, opt, opt.epochs,
               str(save_path / "checkpoints" / "last.pth"))


if __name__ == "__main__":
    main()