"""
Kesifsel veri analizi (EDA) — rapor "Veri Seti" bolumu icin tablolar ve figurler.

Uretilenler:
  - tables/dataset_summary.csv      : veri seti ozet tablosu
  - figures/eda_class_distribution.png
  - figures/eda_samples_per_patient.png
  - figures/eda_feature_correlation.png  (ornek korelasyon isi haritasi)
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from ayarlar import FIG_DIR, TABLE_DIR, GROUP_COL, LABEL_COL, SIDE_COL, CLASS_NAMES
from veri_hazirlik import load_dataset, get_feature_columns, patient_table

sns.set_theme(style="whitegrid", context="talk")


def dataset_summary(df):
    feats = get_feature_columns(df)
    X = df[feats].to_numpy(dtype=float)
    pt = patient_table(df)
    rows = [
        ("Toplam ornek (ROI/kesit)", len(df)),
        ("Toplam hasta (uid)", df[GROUP_COL].nunique()),
        ("Normal ornek", int((df[LABEL_COL] == 0).sum())),
        ("Papilodem ornek", int((df[LABEL_COL] == 1).sum())),
        ("Normal hasta", int((pt.patient_label == 0).sum())),
        ("Papilodem hasta", int((pt.patient_label == 1).sum())),
        ("Ornek/hasta (sabit)", int(df.groupby(GROUP_COL).size().iloc[0])),
        ("Radyomik ozellik sayisi", len(feats)),
        ("Eksik hucre", int(np.isnan(X).sum())),
        ("Sonsuz (inf) hucre", int(np.isinf(X).sum())),
        ("Sabit (0-varyans) ozellik", int((np.nanvar(np.where(np.isinf(X), np.nan, X), axis=0) < 1e-8).sum())),
        ("Sinif dengesizligi (ornek)", round((df[LABEL_COL] == 0).sum() / max((df[LABEL_COL] == 1).sum(), 1), 2)),
    ]
    out = pd.DataFrame(rows, columns=["Olcut", "Deger"])
    out.to_csv(os.path.join(TABLE_DIR, "dataset_summary.csv"), index=False)
    return out


def fig_class_distribution(df):
    pt = patient_table(df)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    s = df[LABEL_COL].value_counts().sort_index()
    axes[0].bar(CLASS_NAMES, s.values, color=["#4C72B0", "#C44E52"])
    axes[0].set_title("Örnek (ROI) Seviyesi Sınıf Dağılımı")
    axes[0].set_ylabel("Örnek sayısı"); axes[0].set_xlabel("Sınıf")
    for i, v in enumerate(s.values):
        axes[0].text(i, v + 5, str(v), ha="center")
    p = pt.patient_label.value_counts().sort_index()
    axes[1].bar(CLASS_NAMES, p.values, color=["#4C72B0", "#C44E52"])
    axes[1].set_title("Hasta Seviyesi Sınıf Dağılımı")
    axes[1].set_ylabel("Hasta sayısı"); axes[1].set_xlabel("Sınıf")
    for i, v in enumerate(p.values):
        axes[1].text(i, v + 0.3, str(v), ha="center")
    fig.suptitle("Sınıf Dağılımı (Dengesizlik ~2.3:1)", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "eda_class_distribution.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_samples_per_patient(df):
    spp = df.groupby([GROUP_COL]).agg(
        n=("SideStandard", "size"), label=(LABEL_COL, "first")).reset_index()
    fig, ax = plt.subplots(figsize=(11, 5))
    side = df.groupby([GROUP_COL, SIDE_COL]).size().unstack(fill_value=0)
    ax.bar(CLASS_NAMES, [side.loc[spp.query("label==0")[GROUP_COL], "Left"].sum(),
                         side.loc[spp.query("label==1")[GROUP_COL], "Left"].sum()],
           label="Left (Sol goz)", color="#55A868")
    ax.bar(CLASS_NAMES, [side.loc[spp.query("label==0")[GROUP_COL], "Right"].sum(),
                         side.loc[spp.query("label==1")[GROUP_COL], "Right"].sum()],
           bottom=[side.loc[spp.query("label==0")[GROUP_COL], "Left"].sum(),
                   side.loc[spp.query("label==1")[GROUP_COL], "Left"].sum()],
           label="Right (Sağ göz)", color="#8172B3")
    ax.set_title("Sınıf ve Göz (Side) Bazında Örnek Dağılımı")
    ax.set_ylabel("Örnek sayısı"); ax.set_xlabel("Sınıf")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "eda_samples_per_patient.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_feature_correlation(df, n=40):
    feats = get_feature_columns(df)[:n]
    X = df[feats].to_numpy(dtype=float)
    X = np.where(np.isinf(X), np.nan, X)
    corr = np.abs(pd.DataFrame(X, columns=feats).corr())
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, cmap="rocket_r", ax=ax, cbar_kws={"label": "|Pearson r|"})
    ax.set_title(f"İlk {n} Öznitelik Arası Mutlak Korelasyon\n(yüksek korelasyon → eleme gerekçesi)")
    ax.set_xlabel("Öznitelik"); ax.set_ylabel("Öznitelik")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "eda_feature_correlation.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    df = load_dataset()
    summ = dataset_summary(df)
    print(summ.to_string(index=False))
    fig_class_distribution(df)
    fig_samples_per_patient(df)
    fig_feature_correlation(df)
    print("EDA figurleri ve ozet tablosu kaydedildi:", FIG_DIR)


if __name__ == "__main__":
    main()
