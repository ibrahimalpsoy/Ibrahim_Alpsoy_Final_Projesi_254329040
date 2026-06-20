"""
KANIT: Optuna ic-CV hizlandirmasi (kestirme), tam pipeline ile BIREBIR ozdestir.

workflow.png'deki "sadik" yontem: her Optuna denemesinde, her ic-fold icin
onisleme + MRMR'i SIFIRDAN fit et, modeli egit, inner-validation'i puanla.

"Kestirme" yontem: onisleme + MRMR siralamasini her ic-fold icin BIR KEZ hesapla;
denemeler yalnizca k (siralamanin on-eki) ve model parametrelerini degistirir.

Bu betik, ayni ic-fold'larda iki yontemin URETTIGI TAHMINLERIN ozdes oldugunu
gosterir. Ozdeslik kosullari:
  - MRMR greedy secimi "prefix-kararli": ilk k = max_k'lik siralamanin ilk k'si.
  - Sutunlar sorted indeksle verilir -> RF/ET/GB rastgele ozellik alt-orneklemesi
    dahil sonuc tam pipeline ile ayni olur.
  - Onisleme ve MRMR model hiperparametrelerinden bagimsiz -> denemeler arasi
    yeniden hesaplamaya gerek yok.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score

from ayarlar import RANDOM_STATE, INNER_FOLDS, MRMR_K_MAX, TABLE_DIR
from veri_hazirlik import load_dataset, split_X_y_groups, patient_table
from onisleme import MRMRSelector
from pipeline import build_preprocessor, build_full_pipeline
from modeller import build_model, MODEL_NAMES
from deney_calistir import patient_level_split, subset_mask

FIXED_PARAMS = {
    "LR": {"C": 1.0, "penalty": "l2", "solver": "lbfgs"},
    "SVM": {"C": 1.0, "gamma": 0.01},
    "RF": {"n_estimators": 200, "max_depth": 6, "min_samples_leaf": 2, "max_features": "sqrt"},
    "ET": {"n_estimators": 200, "max_depth": 6, "min_samples_leaf": 2, "max_features": "sqrt"},
    "GB": {"n_estimators": 150, "learning_rate": 0.1, "max_depth": 3, "subsample": 0.8},
    "KNN": {"n_neighbors": 7, "weights": "uniform", "p": 2},
}
K = 15


def main():
    df = load_dataset()
    X, y, groups, feats = split_X_y_groups(df)
    pt = patient_table(df)

    # Bir dis egitim seti olustur
    tr_set, _, _ = patient_level_split(pt, RANDOM_STATE)
    m = subset_mask(groups, tr_set)
    Xtr, ytr, gtr = X[m], y[m], groups[m]

    # Iki yontemin de AYNI ic-fold'lari kullanmasi icin tek bir split listesi
    sgkf = StratifiedGroupKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(sgkf.split(Xtr, ytr, gtr))

    print(f"{'Model':5s} | {'Sadik (fold macro-F1)':32s} | {'Kestirme (fold macro-F1)':32s} | Tahmin ozdes?")
    print("-" * 110)
    all_ok = True
    table_rows = []
    for name in MODEL_NAMES:
        params = FIXED_PARAMS[name]
        faithful, shortcut = [], []
        preds_match = True
        for tr, va in splits:
            # --- SADIK: tam pipeline, fold'da sifirdan ---
            pipe = build_full_pipeline(name, params, K)
            pipe.fit(Xtr[tr], ytr[tr])
            pf = pipe.predict(Xtr[va])
            faithful.append(f1_score(ytr[va], pf, average="macro", zero_division=0))

            # --- KESTIRME: onisleme+MRMR bir kez, sorted ilk k ---
            pre = build_preprocessor().fit(Xtr[tr], ytr[tr])
            Xtt, Xvv = pre.transform(Xtr[tr]), pre.transform(Xtr[va])
            mr = MRMRSelector(k=min(MRMR_K_MAX, Xtt.shape[1]), random_state=RANDOM_STATE).fit(Xtt, ytr[tr])
            cols = np.sort(mr.ordered_idx_[:K])
            mdl = build_model(name, params)
            mdl.fit(Xtt[:, cols], ytr[tr])
            ps = mdl.predict(Xvv[:, cols])
            shortcut.append(f1_score(ytr[va], ps, average="macro", zero_division=0))

            if not np.array_equal(pf, ps):
                preds_match = False

        same = np.allclose(faithful, shortcut) and preds_match
        all_ok = all_ok and same
        max_diff = float(np.max(np.abs(np.array(faithful) - np.array(shortcut))))
        fa = "[" + ", ".join(f"{v:.4f}" for v in faithful) + "]"
        sh = "[" + ", ".join(f"{v:.4f}" for v in shortcut) + "]"
        print(f"{name:5s} | {fa:32s} | {sh:32s} | {'EVET ✓' if same else 'HAYIR ✗'}")
        table_rows.append({
            "Model": name,
            "Sadik macro-F1 (ort.)": round(float(np.mean(faithful)), 4),
            "Kestirme macro-F1 (ort.)": round(float(np.mean(shortcut)), 4),
            "Maks. mutlak fark": round(max_diff, 6),
            "Tahminler ozdes": "Evet" if (preds_match and same) else "Hayir",
        })

    print("-" * 110)
    print("SONUC:", "TUM MODELLER ICIN KESTIRME == SADIK PIPELINE (birebir ozdes) ✓"
          if all_ok else "FARK BULUNDU — incele! ✗")

    out = pd.DataFrame(table_rows)
    path = os.path.join(TABLE_DIR, "shortcut_verification.csv")
    out.to_csv(path, index=False)
    print("Dogrulama tablosu kaydedildi:", path)
    return all_ok


if __name__ == "__main__":
    ok = main()
    raise SystemExit(0 if ok else 1)
