"""
Istatistiksel analiz + sonuc tablolari + feature stability (odev 14. ve 23. bolum).

Uretilenler (tables/):
  - results_patient_level.csv / results_sample_level.csv : metrik ortalama +/- std
  - results_example_table.csv : odev ornek tablosu (Model | Accuracy | Macro-F1 | ROC-AUC)
  - statistical_tests.csv : Friedman + Wilcoxon (Bonferroni duzeltmeli)
  - feature_stability.csv : secim frekansi esikleri (%50/60/70/80)
  - aggregation_usage.csv : secilen agregasyon stratejilerinin dagilimi
  - ek_gorevler_answers.json : madde 21 sorularina sayisal dayanak
"""
from __future__ import annotations
import os
import json
import itertools
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from ayarlar import ARTIFACT_DIR, TABLE_DIR, STABILITY_THRESHOLDS, ENSEMBLE_MEMBERS
from metrikler import METRIC_KEYS

PRETTY = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
    "f1": "F1", "macro_f1": "Macro-F1", "balanced_accuracy": "Balanced Acc.",
    "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "brier": "Brier", "ece": "ECE-10",
}


def _summary_table(df, level_name):
    rows = []
    for m, g in df.groupby("model"):
        row = {"Model": m}
        for k in METRIC_KEYS:
            row[PRETTY[k]] = f"{g[k].mean():.3f} ± {g[k].std():.3f}"
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("Model").reset_index(drop=True)
    out.to_csv(os.path.join(TABLE_DIR, f"results_{level_name}_level.csv"), index=False)
    return out


def _example_table(pm):
    """Odev 23. bolumdeki ornek tablo: Model | Accuracy | Macro-F1 | ROC-AUC."""
    rows = []
    for m, g in pm.groupby("model"):
        rows.append({
            "Model": m,
            "Accuracy": f"{g.accuracy.mean():.3f}",
            "Macro-F1": f"{g.macro_f1.mean():.3f}",
            "ROC-AUC": f"{g.roc_auc.mean():.3f}",
        })
    order = ["LR", "SVM", "RF", "ET", "GB", "KNN", "Ensemble"]
    out = pd.DataFrame(rows)
    out["__o"] = out.Model.apply(lambda x: order.index(x) if x in order else 99)
    out = out.sort_values("__o").drop(columns="__o").reset_index(drop=True)
    out.to_csv(os.path.join(TABLE_DIR, "results_example_table.csv"), index=False)
    return out


def _statistical_tests(pm, metric="macro_f1"):
    """Friedman (tum modeller) + Wilcoxon (en iyi model vs digerleri, Bonferroni)."""
    pivot = pm.pivot_table(index="split", columns="model", values=metric)
    pivot = pivot.dropna(axis=0)  # tam blok
    models = list(pivot.columns)

    results = []
    # Friedman: tekrarli olcumlerde model farki var mi?
    fr_stat, fr_p = friedmanchisquare(*[pivot[m].values for m in models])
    results.append({"test": "Friedman", "comparison": f"tum modeller ({metric})",
                    "statistic": fr_stat, "p_value": fr_p, "p_bonferroni": fr_p,
                    "significant_0.05": fr_p < 0.05})

    # Wilcoxon: en iyi model vs digerleri (Bonferroni duzeltmeli)
    best = pivot.mean().idxmax()
    others = [m for m in models if m != best]
    n_comp = len(others)
    for m in others:
        diff = pivot[best].values - pivot[m].values
        if np.allclose(diff, 0):
            stat, p = np.nan, 1.0
        else:
            try:
                stat, p = wilcoxon(pivot[best].values, pivot[m].values)
            except ValueError:
                stat, p = np.nan, 1.0
        p_bonf = min(1.0, p * n_comp)
        results.append({"test": "Wilcoxon", "comparison": f"{best} vs {m} ({metric})",
                        "statistic": stat, "p_value": p, "p_bonferroni": p_bonf,
                        "significant_0.05": p_bonf < 0.05})
    out = pd.DataFrame(results)
    # Okunabilirlik icin yuvarla (rapor metni p_value'yu sayisal olarak da kullanir)
    out["statistic"] = out["statistic"].round(3)
    out["p_value"] = out["p_value"].round(5)
    out["p_bonferroni"] = out["p_bonferroni"].round(5)
    out.to_csv(os.path.join(TABLE_DIR, "statistical_tests.csv"), index=False)
    return out, best


def _feature_stability(feats):
    """Secim frekansi esikleri (%50/60/70/80) — kac ozellik esigi asiyor + en sik 15."""
    from collections import Counter
    counts = Counter()
    total = 0
    for model, runs in feats.items():
        for sel in runs:
            counts.update(set(sel))
            total += 1
    freq = {k: v / total for k, v in counts.items()}
    rows = [{"esik": f"≥ %{int(t*100)}",
             "ozellik_sayisi": int(sum(1 for v in freq.values() if v >= t))}
            for t in STABILITY_THRESHOLDS]
    pd.DataFrame(rows).to_csv(os.path.join(TABLE_DIR, "feature_stability.csv"), index=False)

    top = (pd.Series(freq).sort_values(ascending=False).head(15)
           .rename("secim_sikligi").reset_index().rename(columns={"index": "ozellik"}))
    top.to_csv(os.path.join(TABLE_DIR, "top_features.csv"), index=False)
    return rows, top


def _aggregation_usage(cfg):
    usage = cfg[cfg.agg_strategy.notna()].groupby("agg_strategy").size().sort_values(ascending=False)
    out = usage.rename("secilme_sayisi").reset_index()
    out.to_csv(os.path.join(TABLE_DIR, "aggregation_usage.csv"), index=False)
    return out


def _ek_gorev_answers(pm, sm, best, tests):
    """Madde 21 sorularina sayisal dayanak."""
    pm_mean = pm.groupby("model").macro_f1.mean()
    ans = {}
    ans["en_iyi_model"] = {"model": best, "patient_macro_f1": round(float(pm_mean.max()), 4)}
    # ensemble vs en iyi tekli uye
    if "Ensemble" in pm_mean.index:
        member_best = pm_mean[[m for m in ENSEMBLE_MEMBERS if m in pm_mean.index]].max()
        ans["ensemble_vs_tekli"] = {
            "ensemble_macro_f1": round(float(pm_mean.get("Ensemble", np.nan)), 4),
            "en_iyi_uye_macro_f1": round(float(member_best), 4),
            "ensemble_daha_iyi_mi": bool(pm_mean.get("Ensemble", -1) >= member_best),
        }
    # ROC-AUC vs PR-AUC iliskisi
    corr = pm[["roc_auc", "pr_auc"]].corr().iloc[0, 1]
    ans["roc_pr_korelasyon"] = round(float(corr), 4)
    # sample vs patient seviyesi (veri boyutu/agregasyon etkisi)
    ans["sample_vs_patient_macro_f1"] = {
        "sample_ort": round(float(sm.macro_f1.mean()), 4),
        "patient_ort": round(float(pm.macro_f1.mean()), 4),
    }
    with open(os.path.join(TABLE_DIR, "ek_gorevler_answers.json"), "w") as f:
        json.dump(ans, f, indent=2, ensure_ascii=False)
    return ans


def main():
    pm = pd.read_csv(os.path.join(ARTIFACT_DIR, "patient_metrics.csv"))
    sm = pd.read_csv(os.path.join(ARTIFACT_DIR, "sample_metrics.csv"))
    cfg = pd.read_csv(os.path.join(ARTIFACT_DIR, "configs.csv"))
    with open(os.path.join(ARTIFACT_DIR, "feature_selections.json")) as f:
        feats = json.load(f)

    print("=== Hasta seviyesi sonuc tablosu ==="); print(_summary_table(pm, "patient").to_string(index=False))
    _summary_table(sm, "sample")
    print("\n=== Ornek tablo ==="); print(_example_table(pm).to_string(index=False))
    tests, best = _statistical_tests(pm)
    print("\n=== Istatistiksel testler ==="); print(tests.to_string(index=False))
    stab, top = _feature_stability(feats)
    print("\n=== Feature stability ==="); print(pd.DataFrame(stab).to_string(index=False))
    _aggregation_usage(cfg)
    ans = _ek_gorev_answers(pm, sm, best, tests)
    print("\n=== Ek gorev cevaplari ==="); print(json.dumps(ans, indent=2, ensure_ascii=False))
    print("\nTum tablolar kaydedildi:", TABLE_DIR)


if __name__ == "__main__":
    main()
