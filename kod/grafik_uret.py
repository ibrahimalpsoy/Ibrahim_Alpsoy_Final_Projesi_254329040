"""
Zorunlu grafikler (odev 13. bolum) — deney ciktilarindan uretilir.

  1. ROC egrisi (tum modeller, hasta-seviyesi, tum split'ler havuzlanmis)
  2. Precision-Recall egrisi
  3. Confusion matrix (en iyi model, hasta-seviyesi)
  4. Feature importance / secim sikligi (feature stability)
  5. Calibration (reliability) egrisi
  6. Model karsilastirma grafigi (macro-F1 + ROC-AUC, ortalama +/- std)

Tum grafiklerde baslik ve eksen isimleri vardir (odev gereksinimi).
"""
from __future__ import annotations
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix, ConfusionMatrixDisplay,
)
from sklearn.calibration import calibration_curve

from ayarlar import ARTIFACT_DIR, FIG_DIR, CLASS_NAMES
from modeller import MODEL_LABELS

sns.set_theme(style="whitegrid", context="talk")
LEVEL = "patient"   # birincil degerlendirme seviyesi


def _load():
    preds = pd.read_csv(os.path.join(ARTIFACT_DIR, "test_predictions.csv"))
    pm = pd.read_csv(os.path.join(ARTIFACT_DIR, "patient_metrics.csv"))
    sm = pd.read_csv(os.path.join(ARTIFACT_DIR, "sample_metrics.csv"))
    cfg = pd.read_csv(os.path.join(ARTIFACT_DIR, "configs.csv"))
    with open(os.path.join(ARTIFACT_DIR, "feature_selections.json")) as f:
        feats = json.load(f)
    return preds, pm, sm, cfg, feats


def _model_order(pm, available=None):
    order = (pm.groupby("model")["macro_f1"].mean().sort_values(ascending=False).index.tolist())
    if available is not None:
        order = [m for m in order if m in available]
    return order


def fig_roc(preds, order):
    d = preds[preds.level == LEVEL]
    fig, ax = plt.subplots(figsize=(9, 8))
    for m in order:
        sub = d[d.model == m]
        if sub.y_true.nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(sub.y_true, sub.prob)
        ax.plot(fpr, tpr, lw=2, label=f"{m} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Şans (0.5)")
    ax.set_xlabel("Yanlış Pozitif Oranı (1 − Özgüllük)")
    ax.set_ylabel("Doğru Pozitif Oranı (Duyarlılık)")
    ax.set_title("ROC Eğrisi (Hasta Seviyesi — 20 Bölme Havuzlanmış)")
    ax.legend(fontsize=11, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "roc_curve.png"), dpi=150); plt.close(fig)


def fig_pr(preds, order):
    d = preds[preds.level == LEVEL]
    fig, ax = plt.subplots(figsize=(9, 8))
    base = d.y_true.mean()
    for m in order:
        sub = d[d.model == m]
        if sub.y_true.nunique() < 2:
            continue
        prec, rec, _ = precision_recall_curve(sub.y_true, sub.prob)
        apv = average_precision_score(sub.y_true, sub.prob)
        ax.plot(rec, prec, lw=2, label=f"{m} (AP={apv:.3f})")
    ax.axhline(base, ls="--", color="k", lw=1, label=f"Taban (pozitif oran={base:.2f})")
    ax.set_xlabel("Duyarlılık (Recall)"); ax.set_ylabel("Kesinlik (Precision)")
    ax.set_title("Precision-Recall Eğrisi (Hasta Seviyesi)")
    ax.legend(fontsize=11, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "pr_curve.png"), dpi=150); plt.close(fig)


def fig_confusion(preds, cfg, best_model):
    d = preds[(preds.level == LEVEL) & (preds.model == best_model)].copy()
    if d.empty:
        print("UYARI: confusion icin veri yok, atlaniyor."); return
    thr = cfg[cfg.model == best_model][["split", "patient_threshold"]]
    d = d.merge(thr, on="split", how="left")
    d["y_pred"] = (d.prob >= d.patient_threshold).astype(int)
    cm = confusion_matrix(d.y_true, d.y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Karışıklık Matrisi — {best_model} (Hasta Seviyesi)")
    ax.set_xlabel("Tahmin Edilen Sınıf"); ax.set_ylabel("Gerçek Sınıf")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "confusion_matrix.png"), dpi=150); plt.close(fig)


def fig_feature_importance(feats, top=15):
    # Tum modeller arasinda secim sikligi (feature stability)
    from collections import Counter
    counts = Counter()
    total = 0
    for model, runs in feats.items():
        for sel in runs:
            counts.update(sel)
            total += 1
    if total == 0:
        return
    freq = pd.Series({k: v / total for k, v in counts.items()}).sort_values(ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(freq.index[::-1], freq.values[::-1], color="#4C72B0")
    ax.set_xlabel("Seçim Sıklığı (tüm model × bölme)")
    ax.set_ylabel("Radyomik Öznitelik")
    ax.set_title(f"En Sık Seçilen {top} Öznitelik (MRMR Seçim Sıklığı)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "feature_importance.png"), dpi=150); plt.close(fig)


def fig_calibration(preds, best_model):
    d = preds[(preds.level == LEVEL) & (preds.model == best_model)]
    fig, ax = plt.subplots(figsize=(8, 8))
    frac_pos, mean_pred = calibration_curve(d.y_true, d.prob, n_bins=10, strategy="uniform")
    ax.plot(mean_pred, frac_pos, "o-", lw=2, label=best_model)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Mükemmel kalibrasyon")
    ax.set_xlabel("Ortalama Tahmin Olasılığı"); ax.set_ylabel("Gerçek Pozitif Oranı")
    ax.set_title(f"Kalibrasyon (Güvenilirlik) Eğrisi — {best_model}\n(sigmoid kalibrasyon sonrası)")
    ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "calibration_curve.png"), dpi=150); plt.close(fig)


def fig_model_comparison(pm):
    g = pm.groupby("model").agg(
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        auc_mean=("roc_auc", "mean"), auc_std=("roc_auc", "std")).reset_index()
    g = g.sort_values("macro_f1_mean", ascending=False)
    x = np.arange(len(g)); w = 0.38
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.bar(x - w/2, g.macro_f1_mean, w, yerr=g.macro_f1_std, capsize=4,
           label="Macro-F1", color="#4C72B0")
    ax.bar(x + w/2, g.auc_mean, w, yerr=g.auc_std, capsize=4,
           label="ROC-AUC", color="#C44E52")
    ax.set_xticks(x); ax.set_xticklabels(g.model)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Model"); ax.set_ylabel("Skor (ortalama ± std, 20 bölme)")
    ax.set_title("Model Karşılaştırması (Hasta Seviyesi)")
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "model_comparison.png"), dpi=150); plt.close(fig)


def main():
    preds, pm, sm, cfg, feats = _load()
    available = set(preds[preds.level == LEVEL].model.unique())
    order = _model_order(pm, available)
    best = order[0]
    print("Model siralamasi (hasta macro-F1):", order)
    print("En iyi model:", best)
    fig_roc(preds, order)
    fig_pr(preds, order)
    fig_confusion(preds, cfg, best)
    fig_feature_importance(feats)
    fig_calibration(preds, best)
    fig_model_comparison(pm)
    print("Tum zorunlu grafikler kaydedildi:", FIG_DIR)


if __name__ == "__main__":
    main()
