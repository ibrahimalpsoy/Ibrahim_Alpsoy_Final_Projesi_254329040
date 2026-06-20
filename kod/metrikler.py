"""
Performans metrikleri (odev 12. bolum + workflow).

Zorunlu metrikler: Accuracy, Precision, Recall, F1, Macro-F1, ROC-AUC, PR-AUC,
Balanced Accuracy, Brier Score. workflow ayrica ECE-10 (Expected Calibration Error,
10 bin) ister.
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, roc_auc_score, average_precision_score, brier_score_loss,
)

from ayarlar import ECE_N_BINS


def expected_calibration_error(y_true, y_prob, n_bins: int = ECE_N_BINS) -> float:
    """ECE: tahmin guvenini (prob) gercek dogrulukla karsilastirir; esit genislikli bin."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob > lo) & (y_prob <= hi) if i > 0 else (y_prob >= lo) & (y_prob <= hi)
        if mask.sum() == 0:
            continue
        acc = np.mean(y_true[mask] == 1)        # bindeki gercek pozitif orani
        conf = np.mean(y_prob[mask])            # bindeki ortalama guven
        ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Tum zorunlu metrikleri tek sozlukte dondurur."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "brier": brier_score_loss(y_true, y_prob),
        "ece": expected_calibration_error(y_true, y_prob),
    }
    # AUC metrikleri tek sinif varsa tanimsiz; guvenli sekilde NaN
    if len(np.unique(y_true)) > 1:
        out["roc_auc"] = roc_auc_score(y_true, y_prob)
        out["pr_auc"] = average_precision_score(y_true, y_prob)
    else:
        out["roc_auc"] = np.nan
        out["pr_auc"] = np.nan
    return out


METRIC_KEYS = [
    "accuracy", "precision", "recall", "f1", "macro_f1",
    "balanced_accuracy", "roc_auc", "pr_auc", "brier", "ece",
]
