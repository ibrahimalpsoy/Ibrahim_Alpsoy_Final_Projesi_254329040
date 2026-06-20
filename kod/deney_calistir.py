"""
Ana deney orkestratoru — workflow.png'nin birebir uygulamasi.

Her dis dongu (toplam N_OUTER_SPLITS) icin:
  1. Hasta-seviyesi 70/10/20 stratifiye bolme (hasta ortusmesi YOK).
  2. Her model icin:
     a. TRAIN uzerinde Optuna HPO (TPE, macro-F1, ic StratifiedGroupKFold).
     b. TRAIN uzerinde grup-duyarli sigmoid kalibrasyon.
     c. VALIDATION uzerinde esik + hasta-agregasyon stratejisi secimi.
     d. TRAIN+VAL birlestirilip yeniden fit (onisleme+MRMR yeniden ogrenilir).
     e. TEST uzerinde ornek- ve hasta-seviyesi metrik hesabi (test'e dokunulmaz).
  3. Sabit soft-voting ensemble (RF+ET+GB) — test'te ayar yok.
Tum dongulerden sonra: feature stability, agregasyon ile sonuc toplama.

Sonuclar ciktilar/ham_sonuclar/ altina kaydedilir; grafikler ve istatistik testleri
ayri betiklerde bu ciktilardan uretilir.
"""
from __future__ import annotations
import json
import os
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ayarlar import (
    RANDOM_STATE, N_OUTER_SPLITS, N_TRIALS, MODELS_TO_RUN, ENSEMBLE_MEMBERS,
    TEST_FRAC, VAL_FRAC, ARTIFACT_DIR, GROUP_COL, SIDE_COL, LABEL_COL, SMOKE_TEST,
)
from veri_hazirlik import load_dataset, split_X_y_groups, patient_table
from pipeline import (
    optimize_model, fit_calibrated, predict_proba_pos,
    get_selected_feature_names, extract_base_pipeline,
)
from agregasyon import (
    select_aggregation_and_threshold, select_threshold,
    aggregate_to_patients, patient_labels,
)
from metrikler import compute_metrics

warnings.filterwarnings("ignore")


def patient_level_split(pt, seed):
    """Hasta tablosunu sinifa gore stratifiye 70/10/20 boler; uid listeleri dondurur."""
    uids = pt[GROUP_COL].to_numpy()
    labels = pt["patient_label"].to_numpy()
    # once test (%20)
    tr_uids, te_uids, tr_lab, te_lab = train_test_split(
        uids, labels, test_size=TEST_FRAC, stratify=labels, random_state=seed
    )
    # kalan %80 icinden val (%10 toplam -> 0.10/0.80)
    val_rel = VAL_FRAC / (1.0 - TEST_FRAC)
    tr_uids2, val_uids = train_test_split(
        tr_uids, test_size=val_rel, stratify=tr_lab, random_state=seed
    )
    return set(tr_uids2), set(val_uids), set(te_uids)


def subset_mask(groups, uid_set):
    return np.array([g in uid_set for g in groups])


def evaluate_model_on_split(model_name, X, y, groups, sides, feature_names,
                            tr_mask, val_mask, te_mask):
    """Tek model, tek split: HPO -> kalibrasyon -> secim -> refit -> test.

    Donus: dict(sample_metrics, patient_metrics, selection, features, test_probs...)
    """
    Xtr, ytr, gtr = X[tr_mask], y[tr_mask], groups[tr_mask]

    # a. HPO (TRAIN)
    params, k, inner_cv_f1 = optimize_model(model_name, Xtr, ytr, gtr, N_TRIALS)

    # b. Kalibrasyon (TRAIN)
    cal_tr = fit_calibrated(model_name, params, k, Xtr, ytr, gtr)

    # c. Secim (VALIDATION)
    Xval, yval, gval, sval = X[val_mask], y[val_mask], groups[val_mask], sides[val_mask]
    val_prob = predict_proba_pos(cal_tr, Xval)
    sample_thr, _ = select_threshold(yval, val_prob)                     # ornek-seviyesi esik
    agg = select_aggregation_and_threshold(val_prob, gval, sval, yval)   # hasta strateji+esik

    # d. Refit (TRAIN+VAL)
    trval_mask = tr_mask | val_mask
    Xtv, ytv, gtv = X[trval_mask], y[trval_mask], groups[trval_mask]
    cal_final = fit_calibrated(model_name, params, k, Xtv, ytv, gtv)

    # secilen ozellikler (refit edilen pipeline'dan)
    base_pipe = extract_base_pipeline(cal_final)
    selected_features = get_selected_feature_names(base_pipe, feature_names)

    # e. TEST degerlendirme
    Xte, yte, gte, ste = X[te_mask], y[te_mask], groups[te_mask], sides[te_mask]
    test_prob = predict_proba_pos(cal_final, Xte)

    sample_metrics = compute_metrics(yte, test_prob, threshold=sample_thr)

    p_uids, p_scores = aggregate_to_patients(test_prob, gte, ste, agg["strategy"])
    _, p_true = patient_labels(gte, yte)
    patient_metrics = compute_metrics(p_true, p_scores, threshold=agg["threshold"])

    return {
        "params": params, "mrmr_k": k, "inner_cv_macro_f1": inner_cv_f1,
        "sample_threshold": sample_thr,
        "agg_strategy": agg["strategy"], "patient_threshold": agg["threshold"],
        "sample_metrics": sample_metrics, "patient_metrics": patient_metrics,
        "selected_features": selected_features,
        # ensemble ve grafikler icin test ciktilarini sakla
        "test_prob": test_prob, "test_y": yte, "test_groups": gte, "test_sides": ste,
        "val_prob": val_prob, "val_y": yval, "val_groups": gval, "val_sides": sval,
    }


def evaluate_ensemble(member_outputs, member_names):
    """RF+ET+GB kalibre olasiliklarini ortalayarak sabit soft-voting ensemble.

    VALIDATION'da esik+agregasyon secilir, TEST'te uygulanir (test'te ayar yok).
    """
    # ornek olasiliklari ortalama (uyeler ayni split, ayni ornek sirasi)
    val_prob = np.mean([member_outputs[m]["val_prob"] for m in member_names], axis=0)
    test_prob = np.mean([member_outputs[m]["test_prob"] for m in member_names], axis=0)
    ref = member_outputs[member_names[0]]
    yval, gval, sval = ref["val_y"], ref["val_groups"], ref["val_sides"]
    yte, gte, ste = ref["test_y"], ref["test_groups"], ref["test_sides"]

    sample_thr, _ = select_threshold(yval, val_prob)
    agg = select_aggregation_and_threshold(val_prob, gval, sval, yval)

    sample_metrics = compute_metrics(yte, test_prob, threshold=sample_thr)
    _, p_scores = aggregate_to_patients(test_prob, gte, ste, agg["strategy"])
    _, p_true = patient_labels(gte, yte)
    patient_metrics = compute_metrics(p_true, p_scores, threshold=agg["threshold"])
    return {
        "sample_threshold": sample_thr, "agg_strategy": agg["strategy"],
        "patient_threshold": agg["threshold"],
        "sample_metrics": sample_metrics, "patient_metrics": patient_metrics,
        "test_prob": test_prob, "test_y": yte, "test_groups": gte, "test_sides": ste,
    }


def main():
    t0 = time.time()
    df = load_dataset()
    X, y, groups, feature_names = split_X_y_groups(df)
    sides = df[SIDE_COL].to_numpy()
    pt = patient_table(df)

    sample_rows, patient_rows, selection_rows = [], [], []
    feature_records = {}          # model -> list[list[selected feature]] (split basina)
    test_pred_rows = []           # grafikler icin: tum test tahminleri (uzun format)
    config_rows = []              # secilen hiperparametre/strateji kayitlari

    all_models = list(MODELS_TO_RUN)
    include_ensemble = all(m in MODELS_TO_RUN for m in ENSEMBLE_MEMBERS)

    for s in range(N_OUTER_SPLITS):
        seed = RANDOM_STATE + s
        tr_set, val_set, te_set = patient_level_split(pt, seed)
        tr_mask = subset_mask(groups, tr_set)
        val_mask = subset_mask(groups, val_set)
        te_mask = subset_mask(groups, te_set)

        split_outputs = {}
        for model_name in all_models:
            st = time.time()
            out = evaluate_model_on_split(
                model_name, X, y, groups, sides, feature_names,
                tr_mask, val_mask, te_mask,
            )
            split_outputs[model_name] = out

            sample_rows.append({"split": s, "model": model_name, **out["sample_metrics"]})
            patient_rows.append({"split": s, "model": model_name, **out["patient_metrics"]})
            feature_records.setdefault(model_name, []).append(out["selected_features"])
            config_rows.append({
                "split": s, "model": model_name, "mrmr_k": out["mrmr_k"],
                "inner_cv_macro_f1": out["inner_cv_macro_f1"],
                "sample_threshold": out["sample_threshold"],
                "agg_strategy": out["agg_strategy"],
                "patient_threshold": out["patient_threshold"],
                "params": json.dumps(out["params"]),
            })
            # test tahminlerini sakla (ornek-seviyesi)
            for prob, yt, g, sd in zip(out["test_prob"], out["test_y"],
                                       out["test_groups"], out["test_sides"]):
                test_pred_rows.append({"split": s, "model": model_name, "level": "sample",
                                       "group": g, "side": sd, "y_true": int(yt),
                                       "prob": float(prob)})
            # test tahminleri (hasta-seviyesi)
            p_uids, p_scores = aggregate_to_patients(
                out["test_prob"], out["test_groups"], out["test_sides"], out["agg_strategy"])
            _, p_true = patient_labels(out["test_groups"], out["test_y"])
            for u, sc, yt in zip(p_uids, p_scores, p_true):
                test_pred_rows.append({"split": s, "model": model_name, "level": "patient",
                                       "group": u, "side": "", "y_true": int(yt),
                                       "prob": float(sc)})
            print(f"[split {s+1}/{N_OUTER_SPLITS}] {model_name:4s} "
                  f"k={out['mrmr_k']:2d} agg={out['agg_strategy']:18s} "
                  f"test patient macroF1={out['patient_metrics']['macro_f1']:.3f} "
                  f"({time.time()-st:.1f}s)", flush=True)

        # Ensemble (RF+ET+GB)
        if include_ensemble:
            ens = evaluate_ensemble(split_outputs, ENSEMBLE_MEMBERS)
            sample_rows.append({"split": s, "model": "Ensemble", **ens["sample_metrics"]})
            patient_rows.append({"split": s, "model": "Ensemble", **ens["patient_metrics"]})
            config_rows.append({
                "split": s, "model": "Ensemble", "mrmr_k": -1, "inner_cv_macro_f1": np.nan,
                "sample_threshold": ens["sample_threshold"],
                "agg_strategy": ens["agg_strategy"],
                "patient_threshold": ens["patient_threshold"], "params": "{}",
            })
            for prob, yt, g, sd in zip(ens["test_prob"], ens["test_y"],
                                       ens["test_groups"], ens["test_sides"]):
                test_pred_rows.append({"split": s, "model": "Ensemble", "level": "sample",
                                       "group": g, "side": sd, "y_true": int(yt),
                                       "prob": float(prob)})
            p_uids, p_scores = aggregate_to_patients(
                ens["test_prob"], ens["test_groups"], ens["test_sides"], ens["agg_strategy"])
            _, p_true = patient_labels(ens["test_groups"], ens["test_y"])
            for u, sc, yt in zip(p_uids, p_scores, p_true):
                test_pred_rows.append({"split": s, "model": "Ensemble", "level": "patient",
                                       "group": u, "side": "", "y_true": int(yt),
                                       "prob": float(sc)})
            print(f"[split {s+1}/{N_OUTER_SPLITS}] ENS  "
                  f"test patient macroF1={ens['patient_metrics']['macro_f1']:.3f}",
                  flush=True)

        # Ara kayit (cokme durumunda kayip olmasin)
        pd.DataFrame(sample_rows).to_csv(
            os.path.join(ARTIFACT_DIR, "sample_metrics.csv"), index=False)
        pd.DataFrame(patient_rows).to_csv(
            os.path.join(ARTIFACT_DIR, "patient_metrics.csv"), index=False)

    # ---- Kayitlar ----
    pd.DataFrame(sample_rows).to_csv(os.path.join(ARTIFACT_DIR, "sample_metrics.csv"), index=False)
    pd.DataFrame(patient_rows).to_csv(os.path.join(ARTIFACT_DIR, "patient_metrics.csv"), index=False)
    pd.DataFrame(config_rows).to_csv(os.path.join(ARTIFACT_DIR, "configs.csv"), index=False)
    pd.DataFrame(test_pred_rows).to_csv(os.path.join(ARTIFACT_DIR, "test_predictions.csv"), index=False)
    with open(os.path.join(ARTIFACT_DIR, "feature_selections.json"), "w") as f:
        json.dump(feature_records, f, indent=2)

    meta = {
        "n_outer_splits": N_OUTER_SPLITS, "n_trials": N_TRIALS,
        "models": all_models, "ensemble": include_ensemble,
        "smoke_test": SMOKE_TEST, "runtime_sec": time.time() - t0,
    }
    with open(os.path.join(ARTIFACT_DIR, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nTAMAMLANDI — toplam sure {time.time()-t0:.1f}s. Ciktilar: {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
