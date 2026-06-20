"""
Hasta-seviyesi agregasyon stratejileri ve threshold optimizasyonu (workflow).

Her hastanin 14 ornegi (7 kesit x 2 goz) vardir. Model ornek-seviyesinde olasilik
uretir; bunlari hasta-seviyesi tek bir karara indirgememiz gerekir.

workflow.png'de listelenen stratejiler:
    majority vote, mean / max probability, top-3 mean, p90,
    confidence-weighted, entropy-weighted, eye-level

Her strateji ornek olasiliklarini [0,1] araliginda surekli bir HASTA SKORU'na
cevirir. Ardindan dogrulama (validation) seti uzerinde tek bir esik (threshold)
0.05-0.95 araliginda taranarak macro-F1 maksimize edilir. En iyi (strateji, esik)
ikilisi dogrulama setinde secilir ve test setine UYGULANIR (test'e dokunulmaz).
"""
from __future__ import annotations
import numpy as np

from ayarlar import THRESHOLD_GRID_MIN, THRESHOLD_GRID_MAX, THRESHOLD_GRID_STEP
from metrikler import compute_metrics

AGG_STRATEGIES = [
    "majority", "mean", "max", "top3_mean", "p90",
    "confidence_weighted", "entropy_weighted", "eye_level",
]

_EPS = 1e-9


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def patient_score(sample_probs: np.ndarray, sides: np.ndarray, strategy: str) -> float:
    """Bir hastanin ornek olasiliklarindan surekli hasta skoru (in [0,1]) uretir."""
    p = np.asarray(sample_probs, dtype=float)
    if strategy == "mean":
        return float(np.mean(p))
    if strategy == "max":
        return float(np.max(p))
    if strategy == "top3_mean":
        k = min(3, len(p))
        return float(np.mean(np.sort(p)[-k:]))
    if strategy == "p90":
        return float(np.percentile(p, 90))
    if strategy == "majority":
        return float(np.mean(p >= 0.5))                  # pozitif tahmin orani
    if strategy == "confidence_weighted":
        w = np.abs(p - 0.5) + _EPS                        # guven = 0.5'ten uzaklik
        return float(np.sum(w * p) / np.sum(w))
    if strategy == "entropy_weighted":
        w = (1.0 - _binary_entropy(p)) + _EPS             # dusuk entropi -> yuksek agirlik
        return float(np.sum(w * p) / np.sum(w))
    if strategy == "eye_level":
        scores = []
        for s in np.unique(sides):
            scores.append(np.mean(p[sides == s]))         # once goz ici ortalama
        return float(np.mean(scores))                     # sonra gozler arasi ortalama
    raise ValueError(f"Bilinmeyen agregasyon: {strategy}")


def aggregate_to_patients(sample_probs, groups, sides, strategy):
    """Ornek olasiliklarini hasta skorlarina indirger.

    Donus: (patient_uids, patient_scores) — uid sirasi sabit (np.unique sirasi).
    """
    sample_probs = np.asarray(sample_probs, dtype=float)
    groups = np.asarray(groups)
    sides = np.asarray(sides)
    uids = np.unique(groups)
    scores = np.empty(len(uids), dtype=float)
    for i, u in enumerate(uids):
        m = groups == u
        scores[i] = patient_score(sample_probs[m], sides[m], strategy)
    return uids, scores


def patient_labels(groups, y):
    """Her hasta uid'i icin (tek) sinif etiketini dondurur (uid np.unique sirasinda)."""
    groups = np.asarray(groups)
    y = np.asarray(y)
    uids = np.unique(groups)
    labels = np.array([y[groups == u][0] for u in uids])
    return uids, labels


def _threshold_grid():
    n = int(round((THRESHOLD_GRID_MAX - THRESHOLD_GRID_MIN) / THRESHOLD_GRID_STEP)) + 1
    return np.linspace(THRESHOLD_GRID_MIN, THRESHOLD_GRID_MAX, n)


def select_threshold(y_true, scores, objective: str = "macro_f1"):
    """Verilen hasta skorlari icin macro-F1'i maksimize eden esigi bulur.

    Kucuk dogrulama setlerinde (~7 hasta) macro-F1 cogu zaman birden fazla esik
    icin AYNI maksimum degeri alir. En dusuk esigi secmek, "her seyi pozitif"
    dejenere tahminine ve test'te coken macro-F1'e yol acar (ROC-AUC yuksek
    kalsa bile). Bu nedenle optimal esikler arasindan MEDYAN (optimal bolgenin
    merkezi) secilir; bu hala "val'de macro-F1 maksimize" spesifikasyonuna
    uygundur ama uc/dejenere esiklerden kacinir ve daha kararlidir.
    """
    grid = _threshold_grid()
    vals = np.array([compute_metrics(y_true, scores, threshold=t)[objective] for t in grid])
    best_v = float(vals.max())
    optimal = grid[np.isclose(vals, best_v, atol=1e-9)]   # esit-optimal esikler (artan sirali)
    best_t = float(optimal[len(optimal) // 2])            # medyan eleman (optimal bolgenin merkezi)
    return best_t, best_v


# Pruzsuzluk/kararlilik tercih sirasi (kucuk = tercih edilir). Surekli ve iyi
# kalibre olan agregasyonlar, ayristiramayan kucuk val setinde dejenere kararlardan
# (orn. majority + uc esik) kacinmak icin one alinir.
_SMOOTHNESS_RANK = {
    "mean": 0, "confidence_weighted": 1, "entropy_weighted": 2, "top3_mean": 3,
    "p90": 4, "eye_level": 5, "max": 6, "majority": 7,
}


def select_aggregation_and_threshold(val_sample_probs, val_groups, val_sides, val_y,
                                     strategies=AGG_STRATEGIES):
    """Dogrulama setinde en iyi (strateji, esik) ikilisini secer.

    Secim olcutleri (workflow.png ile birebir):
        Birincil  : hasta-seviyesi macro-F1
        Ikincil   : hasta-seviyesi balanced accuracy
        Ucuncul   : pruzsuzluk/kararlilik tercihi (mean > ... > majority)
    Kucuk dogrulama setinde (~7 hasta) birincil olcut sik sik beraberlik yapar;
    ikincil ve ucuncul olcutler dejenere "hepsi tek sinif" kararlarini onler.

    Donus: dict(strategy, threshold, val_macro_f1, val_balanced_acc, all_results)
    """
    _, true_labels = patient_labels(val_groups, val_y)
    results = {}
    best = None
    best_key = None
    for strat in strategies:
        _, scores = aggregate_to_patients(val_sample_probs, val_groups, val_sides, strat)
        t, _ = select_threshold(true_labels, scores)
        m = compute_metrics(true_labels, scores, threshold=t)
        results[strat] = {"threshold": t, "val_macro_f1": m["macro_f1"],
                          "val_balanced_acc": m["balanced_accuracy"]}
        # Sirali anahtar: macro-F1 ↑, balanced acc ↑, pruzsuzluk ↑ (rank ↓)
        key = (m["macro_f1"], m["balanced_accuracy"], -_SMOOTHNESS_RANK[strat])
        if best_key is None or key > best_key:
            best_key = key
            best = {"strategy": strat, "threshold": t,
                    "val_macro_f1": m["macro_f1"], "val_balanced_acc": m["balanced_accuracy"]}
    best["all_results"] = results
    return best
