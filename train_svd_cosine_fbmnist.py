"""
=============================================================================
 train_svd_cosine_fbmnist.py
 SVD Neuron Suppression + Cosine Similarity Classifier
 for Multi-Bias Colour-MNIST

 Exact GMBM evaluation protocol:
   • Same SimpleConvNetCosine backbone (identical extractor to GMBM's
     SimpleConvNet, only the final nn.Linear head replaced with CosineClassifier)
   • Same data splits / loaders / augmentation / ratio as GMBM
   • Same validate() signature → get_unbiased_acc() per bias attribute
   • Same best-model tracking keys: valid1, test1, valid2, test2
   • Same MABA (base / weighted / threshold), MABA-min, MABA-weighted
   • Same SBA metric
   • All metrics reported as GMBM does

 Usage (mirrors GMBM CLI exactly):
   python train_svd_cosine_fbmnist.py \
       --corr1 0.99 --corr2 0.99  \
       --epochs 80 --bs 128 --lr 1e-3 \
       --tau 0.12 --decay_factor 0.96 --tau_cos 0.1 \
       --seed 1 --exp_name run1

 Output: Results-svd-cosine/<exp_name>/
=============================================================================
"""

import argparse
import datetime
import logging
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim

# ── repo-root on sys.path so `data.*`, `utils.*`, `datasets.*` all resolve ──
_REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_REPO_ROOT))

from data.biased_mnist import get_color_mnist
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
# 1.  CLI  (mirrors GMBM + adds SVD/Cosine args)
# ══════════════════════════════════════════════════════════════════════════════

def parse_option():
    p = argparse.ArgumentParser(
        description="SVD+Cosine Debiasing — Multi-Bias Colour-MNIST"
    )
    # Experiment
    p.add_argument("--exp_name",   type=str,   default="test")
    p.add_argument("--gpu",        type=int,   default=0)
    p.add_argument("--seed",       type=int,   default=1)
    p.add_argument("--print_freq", type=int,   default=300)
    p.add_argument("--save_freq",  type=int,   default=200)
    # Dataset — same defaults as GMBM
    p.add_argument("--corr1",  type=float, default=0.99)
    p.add_argument("--corr2",  type=float, default=0.99)
    p.add_argument("--data_root", type=str, default="../data/biased_mnist")
    # Training — same defaults as GMBM
    p.add_argument("--epochs", type=int,   default=80)
    p.add_argument("--bs",     type=int,   default=128)
    p.add_argument("--lr",     type=float, default=1e-3)
    p.add_argument("--ratio",  type=int,   default=10)
    # SVD suppression hyperparams (Stage 1)
    p.add_argument("--tau",          type=float, default=0.12,
                   help="Fraction of top singular directions treated as biased")
    p.add_argument("--decay_factor", type=float, default=0.96,
                   help="Multiplicative decay for high-bias weight columns")
    # Cosine classifier hyperparams (Stage 2)
    p.add_argument("--tau_cos",   type=float, default=0.1,
                   help="Temperature τ for cosine softmax")
    p.add_argument("--learn_tau", action="store_true",
                   help="Learn temperature τ during training")

    opt = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(opt.gpu)
    return opt


# ══════════════════════════════════════════════════════════════════════════════
# 2.  Model: CosineClassifier head + GMBM SimpleConvNet backbone
# ══════════════════════════════════════════════════════════════════════════════

class CosineClassifier(nn.Module):
    """
    Replaces GMBM's nn.Linear(128, 10) head.

    logit_y = cos(W_y, z) / τ  =  (W_y_norm · z_norm) / τ
    """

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
    def tau(self) -> torch.Tensor:
        if self.learn_tau:
            return torch.clamp(self.log_tau.exp(), min=1e-3, max=10.0)
        return self.tau_val

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        W_n = F.normalize(self.weight, p=2, dim=1)   # (C, d)
        z_n = F.normalize(z,           p=2, dim=1)   # (B, d)
        return (z_n @ W_n.T) / self.tau              # (B, C)

    def extra_repr(self) -> str:
        return (f"in={self.weight.shape[1]}, "
                f"out={self.weight.shape[0]}, "
                f"tau={self.tau.item():.4f}, learn_tau={self.learn_tau}")


class SimpleConvNetCosine(nn.Module):
    """
    Identical feature extractor to GMBM's SimpleConvNet.
    ONLY the final nn.Linear(128, 10) head is replaced by CosineClassifier.

    forward() returns (logits, feats) — same signature as GMBM.
    feats[-1] is the RAW (un-normalised) 128-d penultimate vector.
    SVD operates on feats[-1] (raw magnitudes carry bias signal).
    CosineClassifier normalises internally before scoring.
    """

    def __init__(self, kernel_size: int = 7, tau: float = 0.1,
                 learn_tau: bool = False):
        super().__init__()
        padding = kernel_size // 2
        layers = [
            nn.Conv2d(3,   16,  kernel_size, padding=padding),
            nn.BatchNorm2d(16),  nn.ReLU(inplace=True),
            nn.Conv2d(16,  32,  kernel_size, padding=padding),
            nn.BatchNorm2d(32),  nn.ReLU(inplace=True),
            nn.Conv2d(32,  64,  kernel_size, padding=padding),
            nn.BatchNorm2d(64),  nn.ReLU(inplace=True),
            nn.Conv2d(64, 128,  kernel_size, padding=padding),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        ]
        self.extracter = nn.Sequential(*layers)
        self.avgpool   = nn.AdaptiveAvgPool2d((1, 1))
        self.fc        = CosineClassifier(128, 10, tau=tau, learn_tau=learn_tau)
        self.dim_in    = 128

        print(f"SimpleConvNetCosine: kernel_size={kernel_size}, "
              f"tau_cos={tau}, learn_tau={learn_tau}")

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias,   0)

    def forward(self, x: torch.Tensor):
        feats = [None] * 5
        x = self.extracter[0](x);  x = self.extracter[1](x);  x = self.extracter[2](x)
        feats[0] = x
        x = self.extracter[3](x);  x = self.extracter[4](x);  x = self.extracter[5](x)
        feats[1] = x
        x = self.extracter[6](x);  x = self.extracter[7](x);  x = self.extracter[8](x)
        feats[2] = x
        x = self.extracter[9](x);  x = self.extracter[10](x); x = self.extracter[11](x)
        feats[3] = x
        x = self.avgpool(x)
        feats[4] = torch.flatten(x, 1)   # (B, 128) — RAW, un-normalised
        logits   = self.fc(feats[4])      # CosineClassifier normalises internally
        return logits, feats

    def get_feature(self, x: torch.Tensor) -> torch.Tensor:
        x = self.extracter(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)


# ══════════════════════════════════════════════════════════════════════════════
# 3.  SVD Suppression  (Stage 1)
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def svd_suppress(fc_weight: torch.Tensor, Z: torch.Tensor,
                 tau: float, decay_factor: float) -> int:
    Z_np = Z.float().cpu().numpy()
    Z_c  = Z_np - Z_np.mean(axis=0, keepdims=True)

    _, S, Vt     = np.linalg.svd(Z_c, full_matrices=False)
    V            = Vt.T                                      # (D, r)
    n_dirs       = max(1, int(np.ceil(tau * len(S))))
    top_idx      = np.argsort(S)[::-1][:n_dirs]
    bias_scores  = np.linalg.norm(V[:, top_idx], axis=1)    # (D,)
    threshold    = np.percentile(bias_scores, 100.0 * (1.0 - tau))
    high_bias    = np.where(bias_scores >= threshold)[0]

    fc_weight[:, high_bias] *= decay_factor
    return int(len(high_bias))


# ══════════════════════════════════════════════════════════════════════════════
# 4.  Training loop
# ══════════════════════════════════════════════════════════════════════════════

def train(train_loader, model, criterion, optimizer, opt):
    """
    One epoch:
      Stage 1 — SVD suppression on cosine-classifier weight (post gradient step)
      Stage 2 — Cosine head runs automatically inside model.forward()
    """
    model.train()
    avg_loss     = AverageMeter()
    avg_clloss   = AverageMeter()
    n_suppressed = AverageMeter()

    for images, labels, biases, biases2, _ in train_loader:
        optimizer.zero_grad()
        images = images.cuda()
        labels = labels.cuda()
        bsz    = labels.shape[0]

        logits, feats = model(images)

        loss_cl = criterion(logits, labels)
        loss_cl.backward()
        optimizer.step()

        # ── Stage 1: SVD suppression (post-step, no gradient) ────────────────
        n_sup = svd_suppress(
            fc_weight    = model.fc.weight.data,   # CosineClassifier.weight (10, 128)
            Z            = feats[-1].detach(),
            tau          = opt.tau,
            decay_factor = opt.decay_factor,
        )

        avg_loss.update(loss_cl.item(), bsz)
        avg_clloss.update(loss_cl.item(), bsz)
        n_suppressed.update(n_sup, 1)

    return avg_loss.avg, avg_clloss.avg, n_suppressed.avg


# ══════════════════════════════════════════════════════════════════════════════
# 5.  Validation — exact GMBM protocol
# ══════════════════════════════════════════════════════════════════════════════

def validate(val_loader, model):
    """
    Identical signature to GMBM's validate() in cmnist/train_biased_mnist.py:
      Returns (top1_acc, unbiased_acc_bias1, unbiased_acc_bias2)
    """
    model.eval()
    top1   = AverageMeter()
    meter1 = MultiDimAverageMeter(dims=(10, 10))
    meter2 = MultiDimAverageMeter(dims=(10, 10))

    with torch.no_grad():
        for images, labels, biases, biases2, _ in val_loader:
            images  = images.cuda()
            labels  = labels.cuda()
            biases  = biases.cuda()
            biases2 = biases2.cuda()
            bsz     = labels.shape[0]

            output, _ = model(images)
            preds     = output.argmax(dim=1)

            (acc1,) = accuracy(output, labels, topk=(1,))
            top1.update(acc1[0], bsz)

            corrects = (preds == labels).long()
            meter1.add(corrects.cpu(),
                       torch.stack([labels.cpu(), biases.cpu()],  dim=1))
            meter2.add(corrects.cpu(),
                       torch.stack([labels.cpu(), biases2.cpu()], dim=1))

    return top1.avg, meter1.get_unbiased_acc(), meter2.get_unbiased_acc()


# ══════════════════════════════════════════════════════════════════════════════
# 6.  Full evaluation — MABA (base / weighted / threshold) + SBA
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def full_evaluate(model, train_loader, eval_loader, device, split_name="test"):
    model.eval()

    # ── gather train attributes ────────────────────────────────────────────
    tr_labels, tr_b1, tr_b2 = [], [], []
    for _, lbl, b1, b2, _ in train_loader:
        tr_labels.extend(lbl.numpy())
        tr_b1.extend(b1.numpy())
        tr_b2.extend(b2.numpy())
    tr_labels = np.array(tr_labels, dtype=np.int64)
    tr_b1     = np.array(tr_b1,     dtype=np.int64)
    tr_b2     = np.array(tr_b2,     dtype=np.int64)

    # ── gather eval predictions ───────────────────────────────────────────
    ev_preds, ev_labels, ev_b1, ev_b2 = [], [], [], []
    for images, labels, b1, b2, _ in eval_loader:
        images = images.to(device)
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

    # MABA (base)
    maba_avg, maba_var, n_grp = compute_maba(
        preds, tr_labels, tr_b1, tr_b2, labels, b1, b2
    )
    # MABA (weighted)
    maba_w_avg, _ = compute_maba_weighted(
        preds, tr_labels, tr_b1, tr_b2, labels, b1, b2
    )
    # MABA (threshold min_support=5)
    maba_t_avg, maba_t_var = compute_maba_threshold(
        preds, tr_labels, tr_b1, tr_b2, labels, b1, b2, min_support=5
    )
    # SBA
    sba, _ = compute_sba(preds, labels, b1, b2)

    return {
        "split":           split_name,
        "overall_acc":     overall,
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
        f"svd-cosine_mnist_corrA{opt.corr1}-corrB{opt.corr2}"
        f"-{opt.exp_name}-lr{opt.lr}-bs{opt.bs}-seed{opt.seed}"
        f"-tau{opt.tau}-decay{opt.decay_factor}-taucos{opt.tau_cos}"
    )
    opt.exp_name = exp_name

    output_dir = f"Results-svd-cosine/{exp_name}"
    save_path  = Path(output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    (save_path / "checkpoints").mkdir(parents=True, exist_ok=True)

    set_logging(exp_name, "INFO", str(save_path))
    set_seed(opt.seed)
    logging.info(f"save_path: {save_path}")
    logging.info(
        f"Method config:\n"
        f"  SVD    — tau={opt.tau}, decay_factor={opt.decay_factor}\n"
        f"  Cosine — tau_cos={opt.tau_cos}, learn_tau={opt.learn_tau}"
    )

    np.set_printoptions(precision=3)
    torch.set_printoptions(precision=3)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Data loaders (identical to GMBM) ─────────────────────────────────
    root = opt.data_root
    train_loader = get_color_mnist(
        root, batch_size=opt.bs,
        data_label_correlation1=opt.corr1,
        data_label_correlation2=opt.corr2,
        n_confusing_labels=9, split="train",
        seed=opt.seed, aug=True, ratio=opt.ratio,
    )
    logging.info(
        f"confusion_matrix (bias-1)\n"
        f"  original:\n{train_loader.dataset.confusion_matrix_org}\n"
        f"  normalised:\n{train_loader.dataset.confusion_matrix}"
    )

    val_loaders = {
        "valid": get_color_mnist(
            root, batch_size=256,
            data_label_correlation1=0.1, data_label_correlation2=0.1,
            n_confusing_labels=9, split="train_val",
            seed=opt.seed, aug=False,
        ),
        "test": get_color_mnist(
            root, batch_size=256,
            data_label_correlation1=0.1, data_label_correlation2=0.1,
            n_confusing_labels=9, split="valid",
            seed=opt.seed, aug=False,
        ),
    }

    # ── Model ─────────────────────────────────────────────────────────────
    model = SimpleConvNetCosine(
        kernel_size=7, tau=opt.tau_cos, learn_tau=opt.learn_tau
    ).cuda()

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=opt.lr)
    # GMBM uses no LR decay milestones for CMNIST
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[], gamma=0.1)

    logging.info(
        "\n"
        "╔══════════════════════════════════════════════════════════╗\n"
        "║  METHOD: SVD Neuron Suppression + Cosine Classifier      ║\n"
        "║  Stage 1 — SVD Suppression (every mini-batch):           ║\n"
        "║    · Thin SVD of penultimate features Z                  ║\n"
        "║    · Flag dims aligned with top-τ variance directions    ║\n"
        "║    · Soft-decay their CosineClassifier weight columns    ║\n"
        "║  Stage 2 — Cosine Classifier (architecture):             ║\n"
        "║    · logit_y = cos(W_y, z) / τ_cos                      ║\n"
        "║    · Magnitude completely ignored → direction only       ║\n"
        "╚══════════════════════════════════════════════════════════╝"
    )

    # ── Training loop (same tracking as GMBM) ────────────────────────────
    best_accs   = {"valid1": 0.0, "test1": 0.0, "valid2": 0.0, "test2": 0.0}
    best_epochs = {k: 0 for k in best_accs}
    best_stats  = {}
    start_time  = time.time()

    for epoch in range(1, opt.epochs + 1):
        logging.info(f"[{epoch}/{opt.epochs}] LR: {scheduler.get_last_lr()[0]:.6f}")

        loss, cl_loss, n_sup_avg = train(
            train_loader, model, criterion, optimizer, opt
        )
        logging.info(
            f"[{epoch}/{opt.epochs}] "
            f"Loss: {loss:.4f}  CE(cosine): {cl_loss:.4f}  "
            f"AvgSuppressedDims/batch: {n_sup_avg:.1f}  "
            f"tau_cos: {model.fc.tau.item():.4f}"
        )
        scheduler.step()

        # ── Per-epoch validation (same as GMBM) ──────────────────────────
        _, ub_train1, ub_train2 = validate(train_loader, model)
        logging.info(
            f"Train unbiased acc — bias1: {ub_train1.item()*100:.2f}%  "
            f"bias2: {ub_train2.item()*100:.2f}%"
        )

        stats = {"epoch": epoch}
        for key, vloader in val_loaders.items():
            _, acc_ub1, acc_ub2 = validate(vloader, model)
            stats[f"{key}1/acc_unbiased"] = acc_ub1.item() * 100
            stats[f"{key}2/acc_unbiased"] = acc_ub2.item() * 100

        logging.info(f"[{epoch}/{opt.epochs}] {pretty_dict(**stats)}")

        # ── Best-model tracking (same keys as GMBM) ───────────────────────
        for tag in best_accs:
            val = stats[f"{tag}/acc_unbiased"]
            if val > best_accs[tag]:
                best_accs[tag]   = val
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

    # ── Final comprehensive evaluation ───────────────────────────────────
    logging.info(f"\n{'═'*70}")
    logging.info("FINAL EVALUATION — loading best_test1 model")
    logging.info(f"{'═'*70}")

    best_ckpt = str(save_path / "checkpoints" / "best_test1.pth")
    if Path(best_ckpt).exists():
        model.load_state_dict(load_model(best_ckpt))
        logging.info(f"Loaded checkpoint: {best_ckpt}")

    for split_name, loader in [("valid", val_loaders["valid"]),
                                ("test",  val_loaders["test"])]:
        res = full_evaluate(model, train_loader, loader, device, split_name)
        logging.info(f"\n{'─'*70}")
        logging.info(f"[FINAL] {split_name.upper()}")
        logging.info(f"  Overall Acc          : {res['overall_acc']:.4f}%")
        logging.info(f"  MABA (base)          : avg={res['maba_avg']:.4f}  "
                     f"var={res['maba_var']:.4f}  n={res['maba_n_groups']}")
        logging.info(f"  MABA (weighted avg)  : {res['maba_weighted']:.4f}")
        logging.info(f"  MABA (threshold=5)   : avg={res['maba_thresh_avg']:.4f}  "
                     f"var={res['maba_thresh_var']:.4f}")
        logging.info(f"  SBA                  : {res['sba']:.4f}")
        logging.info(f"{'─'*70}")

    total_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    logging.info(f"Total training time: {total_time}")

    # Save last checkpoint
    save_model(model, optimizer, opt, opt.epochs,
               str(save_path / "checkpoints" / "last.pth"))


if __name__ == "__main__":
    main()