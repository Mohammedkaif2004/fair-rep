"""
utils/utils.py
Shared utilities — exact parity with GMBM's utils/utils.py
"""
import os
import random
import numpy as np
import torch
from itertools import product as iproduct


# ══════════════════════════════════════════════════════════════════════════════
# Reproducibility
# ══════════════════════════════════════════════════════════════════════════════

def set_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ══════════════════════════════════════════════════════════════════════════════
# Meters — identical to GMBM
# ══════════════════════════════════════════════════════════════════════════════

class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0

    def update(self, val, n=1):
        self.val    = val
        self.sum   += val * n
        self.count += n
        self.avg    = self.sum / self.count


class MultiDimAverageMeter:
    """
    Per-(class, bias) accuracy tracker.
    Exactly mirrors GMBM's MultiDimAverageMeter:
      get_unbiased_acc() — mean over all valid (class, bias) cells  (CMNIST)
      get_mean()         — full (C, C) matrix returned               (CelebA)
    """

    def __init__(self, dims):
        self.dims = dims
        self.cum  = torch.zeros(dims, dtype=torch.float)
        self.cnt  = torch.zeros(dims, dtype=torch.float)

    def add(self, correct: torch.Tensor, attrs: torch.Tensor):
        """
        correct : (B,) long tensor  — 1 if prediction correct, 0 otherwise
        attrs   : (B, 2) long tensor — [:,0] = class label, [:,1] = bias label
        """
        for c, a in zip(correct, attrs):
            self.cum[a[0], a[1]] += c.item()
            self.cnt[a[0], a[1]] += 1

    def get_unbiased_acc(self) -> torch.Tensor:
        """Mean accuracy across all non-empty (label, bias) cells — CMNIST."""
        valid    = self.cnt > 0
        per_cell = self.cum[valid] / self.cnt[valid]
        return per_cell.mean()

    def get_mean(self) -> torch.Tensor:
        """
        Returns the full (C, C) per-cell accuracy matrix — CelebA.
        Empty cells get 0.
        """
        valid = self.cnt > 0
        out   = torch.zeros_like(self.cum)
        out[valid] = self.cum[valid] / self.cnt[valid]
        return out


# ══════════════════════════════════════════════════════════════════════════════
# Accuracy helper — identical to GMBM
# ══════════════════════════════════════════════════════════════════════════════

def accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        maxk = max(topk)
        bs   = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred    = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            ck = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(ck.mul_(100.0 / bs))
        return res


# ══════════════════════════════════════════════════════════════════════════════
# Checkpoint helpers — identical to GMBM
# ══════════════════════════════════════════════════════════════════════════════

def save_model(model, optimizer, opt, epoch, save_file):
    os.makedirs(os.path.dirname(save_file), exist_ok=True)
    torch.save({
        "model":     model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch":     epoch,
        "opt":       vars(opt) if not isinstance(opt, dict) else opt,
    }, save_file)


def load_model(path):
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "model" in ckpt:
        return ckpt["model"]
    return ckpt


# ══════════════════════════════════════════════════════════════════════════════
# Logging helper — identical to GMBM
# ══════════════════════════════════════════════════════════════════════════════

def pretty_dict(**kwargs) -> dict:
    return {
        k: f"{v:.4f}" if isinstance(v, float) else v
        for k, v in kwargs.items()
    }


# ══════════════════════════════════════════════════════════════════════════════
# Bias metrics — exact parity with GMBM
# ══════════════════════════════════════════════════════════════════════════════

def compute_bias(labels, bias1, bias2):
    """
    Enumerate (group, attribute-subset) co-occurrence counts.
    Verbatim from GMBM's compute_bias().
    """
    bias_counts = {}
    for g in np.unique(labels):
        for a1, a2 in iproduct([True, False], repeat=2):
            if not (a1 or a2):
                continue

            if a1 and a2:
                subset = list(zip(bias1, bias2))
            elif a1:
                subset = list(zip(bias1, [None] * len(bias2)))
            else:
                subset = list(zip([None] * len(bias1), bias2))

            for a in set(subset):
                count = np.sum(
                    (labels == g) & (np.array(subset) == a).all(axis=1)
                )
                bias_counts[(g, a)] = count

    return bias_counts


def compute_maba(preds, labels_train, bias1_train, bias2_train,
                 labels_eval, bias1_eval, bias2_eval):
    """
    Base MABA — exact parity with GMBM's compute_maba().

    FIX: condition is train_bias > (100 / n_classes), NOT (1 / n_classes).
    train_bias is already multiplied by 100 (it's a percentage), so the
    uniform baseline for 2 classes is 50.0, not 0.5.

    Returns: (avg_abs_delta, var_delta, n_qualifying_groups)
    """
    bias_train = compute_bias(labels_train, bias1_train, bias2_train)
    bias_test  = compute_bias(preds,        bias1_eval,  bias2_eval)

    uniq_train = np.unique(labels_train)
    uniq_preds = np.unique(preds)

    train_totals = {}
    for _, a in bias_train:
        train_totals[a] = sum(bias_train.get((g, a), 0) for g in uniq_train)

    test_totals = {}
    for _, a in bias_test:
        test_totals[a] = sum(bias_test.get((g, a), 0) for g in uniq_preds)

    delta_gm = {}
    for key in bias_train:
        _, attr_set = key
        train_num   = bias_train[key]
        train_denom = train_totals.get(attr_set, 1) or 1
        train_bias  = (train_num / train_denom) * 100

        test_num    = bias_test.get(key, 0)
        test_denom  = test_totals.get(attr_set, 1) or 1
        test_bias   = (test_num / test_denom) * 100

        # CORRECTED: train_bias is in % so threshold is 100/n_classes (e.g. 50.0 for binary)
        if train_bias > (100 / len(uniq_train)):
            delta_gm[key] = test_bias - train_bias

    vals        = list(delta_gm.values())
    avg_abs     = float(np.mean(np.abs(vals))) if vals else 0.0
    var_        = float(np.var(vals))           if vals else 0.0
    return avg_abs, var_, len(vals)


def compute_maba_weighted(preds, labels_train, bias1_train, bias2_train,
                          labels_eval, bias1_eval, bias2_eval):
    """
    MABA with weighted averaging — exact parity with GMBM's compute_maba_weighted().

    FIX: same threshold correction as compute_maba above.

    Returns: (weighted_avg, np.nan)
    """
    bias_train = compute_bias(labels_train, bias1_train, bias2_train)
    bias_test  = compute_bias(preds,        bias1_eval,  bias2_eval)

    uniq_train = np.unique(labels_train)
    uniq_preds = np.unique(preds)

    train_totals = {}
    for _, a in bias_train:
        train_totals[a] = sum(bias_train.get((g, a), 0) for g in uniq_train)

    test_totals = {}
    for _, a in bias_test:
        test_totals[a] = sum(bias_test.get((g, a), 0) for g in uniq_preds)

    delta_gm = {}
    for key in bias_train:
        _, attr_set = key
        train_num   = bias_train[key]
        train_denom = train_totals.get(attr_set, 1) or 1
        train_bias  = (train_num / train_denom) * 100

        test_num    = bias_test.get(key, 0)
        test_denom  = test_totals.get(attr_set, 1) or 1
        test_bias   = (test_num / test_denom) * 100

        # CORRECTED: threshold is 100/n_classes
        if train_bias > (100 / len(uniq_train)):
            delta_gm[key] = test_bias - train_bias

    weighted_sum = 0.0
    total_support = 0
    for key, delta in delta_gm.items():
        attr_set    = key[1]
        denom       = train_totals.get(attr_set, 1) or 1
        weighted_sum  += np.abs(delta) * denom
        total_support += denom

    avg = weighted_sum / total_support if total_support > 0 else 0.0
    return avg, float("nan")


def compute_maba_threshold(preds, labels_train, bias1_train, bias2_train,
                           labels_eval, bias1_eval, bias2_eval,
                           min_support: int = 5):
    """
    MABA with minimum support threshold — exact parity with GMBM's
    compute_maba_with_threshold().

    FIX: same threshold correction as compute_maba above.

    Returns: (avg_abs_delta, var_delta)
    """
    bias_train = compute_bias(labels_train, bias1_train, bias2_train)
    bias_test  = compute_bias(preds,        bias1_eval,  bias2_eval)

    uniq_train = np.unique(labels_train)
    uniq_preds = np.unique(preds)

    train_totals = {}
    for _, a in bias_train:
        train_totals[a] = sum(bias_train.get((g, a), 0) for g in uniq_train)

    test_totals = {}
    for _, a in bias_test:
        test_totals[a] = sum(bias_test.get((g, a), 0) for g in uniq_preds)

    delta_gm = {}
    for key in bias_train:
        _, attr_set = key
        train_num   = bias_train[key]
        train_denom = train_totals.get(attr_set, 1) or 1
        train_bias  = (train_num / train_denom) * 100

        test_num    = bias_test.get(key, 0)
        test_denom  = test_totals.get(attr_set, 1) or 1
        test_bias   = (test_num / test_denom) * 100

        # CORRECTED: threshold is 100/n_classes
        if train_denom >= min_support and train_bias > (100 / len(uniq_train)):
            delta_gm[key] = test_bias - train_bias

    vals    = [v for v in delta_gm.values() if v is not None]
    avg_abs = float(np.mean(np.abs(vals))) if vals else 0.0
    var_    = float(np.var(vals)) if len(vals) > 1 else 0.0
    return avg_abs, var_


def compute_sba(preds, labels_eval, bias1_eval, bias2_eval):
    """
    Scaled Bias Amplification — exact parity with GMBM's compute_sba().
    Uses TEST labels (not train) as the actual distribution baseline.
    scale_factor = 1 / (sqrt(denom) + 1e-6)

    Returns: (avg_sba, delta_sba_dict)
    """
    bias_actual = compute_bias(labels_eval, bias1_eval, bias2_eval)
    bias_model  = compute_bias(preds,       bias1_eval, bias2_eval)

    uniq = np.unique(labels_eval)
    totals_actual = {}
    for _, a in bias_actual:
        totals_actual[a] = sum(bias_actual.get((g, a), 0) for g in uniq)

    delta_sba = {}
    for key in bias_actual:
        _, attr_set  = key
        actual_num   = bias_actual[key]
        model_num    = bias_model.get(key, 0)
        denom        = totals_actual.get(attr_set, 1) or 1

        actual_bias  = (actual_num / denom) * 100
        model_bias_  = (model_num  / denom) * 100
        delta        = model_bias_ - actual_bias
        scale_factor = 1.0 / (np.sqrt(denom) + 1e-6)
        delta_sba[key] = delta * scale_factor

    avg_sba = float(np.mean(np.abs(list(delta_sba.values()))))
    return avg_sba, delta_sba