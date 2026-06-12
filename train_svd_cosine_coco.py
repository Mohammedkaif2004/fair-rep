"""
=============================================================================
 train_svd_cosine_coco.py
 SVD Neuron Suppression + Cosine Similarity Classifier
 for MS-COCO Gender Classification

 Target  : Gender  (0 = Female, 1 = Male) — derived from captions
 Bias 1  : Sports objects   (sports ball, skateboard, surfboard, ...)
 Bias 2  : Kitchen objects  (oven, refrigerator, fork, knife, ...)

 Dataset path (fixed): /home/lossfunc/coco
   Expected layout:
     /home/lossfunc/coco/train2017/
     /home/lossfunc/coco/val2017/
     /home/lossfunc/coco/annotations/captions_train2017.json
     /home/lossfunc/coco/annotations/instances_train2017.json
     /home/lossfunc/coco/annotations/captions_val2017.json
     /home/lossfunc/coco/annotations/instances_val2017.json

 Usage:
   python train_svd_cosine_coco.py \
       --root_dir /home/lossfunc/coco \
       --epochs 50 --bs 128 --lr 1e-4 \
       --tau 0.12 --decay_factor 0.96 --tau_cos 0.1 \
       --decay_epochs 20 35 \
       --seed 42 --exp_name run1

 Output: Results-svd-cosine-coco/<exp_name>/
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

from data.coco_dataloader2 import create_dataloader
from utils.logging import set_logging
from utils.utils import (
    AverageMeter,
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
# 1.  CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_option():
    p = argparse.ArgumentParser(
        description="SVD+Cosine Debiasing — MS-COCO Gender Classification"
    )
    p.add_argument("--exp_name",   type=str,   default="test")
    p.add_argument("--gpu",        type=int,   default=0)
    p.add_argument("--seed",       type=int,   default=42)
    p.add_argument("--print_freq", type=int,   default=300)
    p.add_argument("--save_freq",  type=int,   default=200)
    # Data — fixed COCO path
    p.add_argument("--root_dir", type=str,
                   default="/home/lossfunc/coco",
                   help="COCO root: must contain train2017/, val2017/, annotations/")
    p.add_argument("--num_workers", type=int, default=4)
    # Training
    p.add_argument("--epochs",  type=int,   default=50)
    p.add_argument("--bs",      type=int,   default=128)
    p.add_argument("--lr",      type=float, default=1e-4)
    p.add_argument("--decay_epochs", type=int, nargs="+", default=[20, 35])
    # SVD
    p.add_argument("--tau",          type=float, default=0.12)
    p.add_argument("--decay_factor", type=float, default=0.96)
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
    def __init__(self, in_features, num_classes, tau=0.1, learn_tau=False):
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
    Only nn.Linear(512, 2) → CosineClassifier(512, 2).
    forward() returns (logits, out) — same signature as GMBM.
    """

    def __init__(self, num_classes=2, pretrained=True,
                 tau=0.1, learn_tau=False):
        super().__init__()
        base     = resnet18(pretrained=pretrained)
        modules  = list(base.children())[:-1]
        self.extractor   = nn.Sequential(*modules)
        self.embed_size  = 512
        self.num_classes = num_classes
        self.fc = CosineClassifier(512, num_classes, tau=tau, learn_tau=learn_tau)
        print(f"ResNet18Cosine(COCO) — classes={num_classes} pretrained={pretrained} "
              f"tau_cos={tau}")

    def forward(self, x):
        out = self.extractor(x).squeeze(-1).squeeze(-1)
        out.requires_grad_(True)
        logits = self.fc(out)
        return logits, out


# ══════════════════════════════════════════════════════════════════════════════
# 3.  SVD Suppression
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def svd_suppress(fc_weight, Z, tau, decay_factor):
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

    for images, labels, biases in train_loader:
        optimizer.zero_grad()
        images = images.cuda()
        labels = labels.cuda()
        bsz    = labels.shape[0]

        logits, features = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        n_sup = svd_suppress(
            model.fc.weight.data, features.detach(),
            tau=opt.tau, decay_factor=opt.decay_factor
        )
        avg_loss.update(loss.item(), bsz)
        n_suppressed.update(n_sup, 1)

    return avg_loss.avg, n_suppressed.avg


# ══════════════════════════════════════════════════════════════════════════════
# 5.  Evaluation — exact GMBM protocol (evaluate_coco.py)
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate_groupwise(model, test_loader, device, split_name="test"):
    """
    Exact parity with GMBM's evaluate_groupwise() in coco/evaluate_coco.py.
    """
    model.eval()
    correct = 0
    total   = 0
    group_metrics_1 = {(0,0): [0,0], (0,1): [0,0], (1,0): [0,0], (1,1): [0,0]}
    group_metrics_2 = {(0,0): [0,0], (0,1): [0,0], (1,0): [0,0], (1,1): [0,0]}

    for images, labels, biases in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs, _ = model(images)
        _, predicted = torch.max(outputs, 1)

        correct += (predicted == labels).sum().item()
        total   += labels.size(0)

        for i in range(labels.size(0)):
            g1 = (labels[i].item(), biases[i][0].item())
            g2 = (labels[i].item(), biases[i][1].item())
            group_metrics_1[g1][0] += (predicted[i] == labels[i]).item()
            group_metrics_1[g1][1] += 1
            group_metrics_2[g2][0] += (predicted[i] == labels[i]).item()
            group_metrics_2[g2][1] += 1

    overall = 100 * correct / total if total > 0 else 0.0

    def grp_acc(gm, key):
        n = gm[key][1]
        return 100 * gm[key][0] / n if n > 0 else 0.0

    unbiased_acc_1 = sum(grp_acc(group_metrics_1, k) for k in group_metrics_1) / 4
    unbiased_acc_2 = sum(grp_acc(group_metrics_2, k) for k in group_metrics_2) / 4

    conflict_acc_1 = (grp_acc(group_metrics_1, (1,0)) +
                      grp_acc(group_metrics_1, (0,1))) / 2
    conflict_acc_2 = (grp_acc(group_metrics_2, (1,1)) +
                      grp_acc(group_metrics_2, (0,0))) / 2

    cells1 = {str(k): grp_acc(group_metrics_1, k) for k in group_metrics_1}
    cells2 = {str(k): grp_acc(group_metrics_2, k) for k in group_metrics_2}

    return {
        "split":           split_name,
        "overall_acc":     overall,
        "unbiased_acc_1":  unbiased_acc_1,
        "unbiased_acc_2":  unbiased_acc_2,
        "conflict_acc_1":  conflict_acc_1,
        "conflict_acc_2":  conflict_acc_2,
        "group_cells_1":   cells1,
        "group_cells_2":   cells2,
    }


@torch.no_grad()
def full_evaluate(model, train_loader, eval_loader, device, split_name="test"):
    """
    MABA (base / weighted / threshold) + SBA — exact parity with
    coco/evaluate_coco_maba2.py and coco/sba_metric_coco.py.
    """
    model.eval()

    tr_labels, tr_b1, tr_b2 = [], [], []
    for _, lbl, biases in train_loader:
        tr_labels.extend(lbl.numpy())
        tr_b1.extend(biases[:, 0].numpy())
        tr_b2.extend(biases[:, 1].numpy())
    tr_labels = np.array(tr_labels, dtype=np.int64)
    tr_b1     = np.array(tr_b1,     dtype=np.int64)
    tr_b2     = np.array(tr_b2,     dtype=np.int64)

    ev_preds, ev_labels, ev_b1, ev_b2 = [], [], [], []
    for images, labels, biases in eval_loader:
        images = images.to(device)
        outputs, _ = model(images)
        _, predicted = torch.max(outputs, 1)
        ev_preds.extend(predicted.cpu().numpy())
        ev_labels.extend(labels.numpy())
        ev_b1.extend(biases[:, 0].numpy())
        ev_b2.extend(biases[:, 1].numpy())

    preds  = np.array(ev_preds,  dtype=np.int64)
    labels = np.array(ev_labels, dtype=np.int64)
    b1     = np.array(ev_b1,     dtype=np.int64)
    b2     = np.array(ev_b2,     dtype=np.int64)

    maba_avg, maba_var, n_grp = compute_maba(
        preds, tr_labels, tr_b1, tr_b2, labels, b1, b2)
    maba_w_avg, _ = compute_maba_weighted(
        preds, tr_labels, tr_b1, tr_b2, labels, b1, b2)
    maba_t_avg, maba_t_var = compute_maba_threshold(
        preds, tr_labels, tr_b1, tr_b2, labels, b1, b2, min_support=5)
    sba, _ = compute_sba(preds, labels, b1, b2)

    return {
        "maba_avg":        maba_avg,
        "maba_var":        maba_var,
        "maba_n_groups":   n_grp,
        "maba_weighted":   maba_w_avg,
        "maba_thresh_avg": maba_t_avg,
        "maba_thresh_var": maba_t_var,
        "sba":             sba,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 6.  main()
# ══════════════════════════════════════════════════════════════════════════════

def main():
    opt = parse_option()

    exp_name = (
        f"svd-cosine-coco-{opt.exp_name}"
        f"-lr{opt.lr}-bs{opt.bs}-seed{opt.seed}"
        f"-tau{opt.tau}-decay{opt.decay_factor}-taucos{opt.tau_cos}"
    )
    opt.exp_name = exp_name

    output_dir = f"Results-svd-cosine-coco/{exp_name}"
    save_path  = Path(output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    (save_path / "checkpoints").mkdir(parents=True, exist_ok=True)

    set_logging(exp_name, "INFO", str(save_path))
    set_seed(opt.seed)
    logging.info(f"save_path: {save_path}")
    logging.info(
        f"Method: SVD+Cosine | "
        f"tau={opt.tau} decay={opt.decay_factor} tau_cos={opt.tau_cos} "
        f"lr_decay_epochs={opt.decay_epochs}"
    )
    logging.info(f"COCO root: {opt.root_dir}")

    np.set_printoptions(precision=3)
    torch.set_printoptions(precision=3)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = opt.root_dir

    # ── Data — same as GMBM coco_train_bgs.py ────────────────────────────
    logging.info("Building train dataloader …")
    train_loader = create_dataloader(
        image_dir=os.path.join(root, "train2017"),
        captions_path=os.path.join(root, "annotations/captions_train2017.json"),
        instances_path=os.path.join(root, "annotations/instances_train2017.json"),
        shuffle=True, batch_size=opt.bs, num_workers=opt.num_workers,
    )
    logging.info("Building test dataloader …")
    test_loader = create_dataloader(
        image_dir=os.path.join(root, "val2017"),
        captions_path=os.path.join(root, "annotations/captions_val2017.json"),
        instances_path=os.path.join(root, "annotations/instances_val2017.json"),
        shuffle=False, batch_size=opt.bs, num_workers=opt.num_workers,
    )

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

    # ── Training ──────────────────────────────────────────────────────────
    best_acc   = 0.0
    best_epoch = 0
    start_time = time.time()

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

        gw = evaluate_groupwise(model, test_loader, device, "test")
        logging.info(
            f"[{epoch}/{opt.epochs}] "
            f"Overall: {gw['overall_acc']:.2f}%  "
            f"Unbiased1: {gw['unbiased_acc_1']:.2f}%  "
            f"Unbiased2: {gw['unbiased_acc_2']:.2f}%  "
            f"Conflict1: {gw['conflict_acc_1']:.2f}%  "
            f"Conflict2: {gw['conflict_acc_2']:.2f}%"
        )

        if gw["overall_acc"] > best_acc:
            best_acc   = gw["overall_acc"]
            best_epoch = epoch
            save_model(model, optimizer, opt, epoch,
                       str(save_path / "checkpoints" / "best_model.pth"))
            logging.info(
                f"  ★ New best overall acc: {best_acc:.2f}% at epoch {epoch}"
            )

        save_model(model, optimizer, opt, epoch,
                   str(save_path / "checkpoints" / "last.pth"))

        logging.info(
            f"  Elapsed: {str(datetime.timedelta(seconds=int(time.time()-start_time)))}"
        )

    # ── Final comprehensive evaluation ───────────────────────────────────
    logging.info(f"\n{'═'*70}")
    logging.info(f"FINAL EVALUATION — best model: epoch {best_epoch}")

    best_ckpt = str(save_path / "checkpoints" / "best_model.pth")
    if Path(best_ckpt).exists():
        model.load_state_dict(load_model(best_ckpt))

    gw = evaluate_groupwise(model, test_loader, device, "test")
    maba_res = full_evaluate(model, train_loader, test_loader, device, "test")

    logging.info(f"\n{'─'*70}")
    logging.info("[FINAL] TEST")
    logging.info(f"  Overall Acc              : {gw['overall_acc']:.4f}%")
    logging.info(f"  Unbiased Acc (bias1/sports): {gw['unbiased_acc_1']:.4f}%")
    logging.info(f"  Unbiased Acc (bias2/kitchen): {gw['unbiased_acc_2']:.4f}%")
    logging.info(
        f"  Bias-Conflicting Acc (bias1): {gw['conflict_acc_1']:.4f}%"
        f"  [GMBM: (1,0)+(0,1)/2]"
    )
    logging.info(
        f"  Bias-Conflicting Acc (bias2): {gw['conflict_acc_2']:.4f}%"
        f"  [GMBM: (1,1)+(0,0)/2]"
    )
    logging.info("  Per-cell breakdown (bias1):")
    for k, v in gw["group_cells_1"].items():
        logging.info(f"    {k}: {v:.4f}%")
    logging.info("  Per-cell breakdown (bias2):")
    for k, v in gw["group_cells_2"].items():
        logging.info(f"    {k}: {v:.4f}%")
    logging.info(
        f"  MABA (base)          : avg={maba_res['maba_avg']:.4f}  "
        f"var={maba_res['maba_var']:.4f}  n={maba_res['maba_n_groups']}"
    )
    logging.info(f"  MABA (weighted avg)  : {maba_res['maba_weighted']:.4f}")
    logging.info(
        f"  MABA (threshold=5)   : avg={maba_res['maba_thresh_avg']:.4f}  "
        f"var={maba_res['maba_thresh_var']:.4f}"
    )
    logging.info(f"  SBA                  : {maba_res['sba']:.4f}")
    logging.info(f"{'─'*70}")

    total_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    logging.info(f"Total training time: {total_time}")


if __name__ == "__main__":
    main()