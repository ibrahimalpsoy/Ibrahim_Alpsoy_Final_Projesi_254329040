"""
Cekirdek modelleme pipeline'i: leakage-safe onisleme + MRMR + Optuna HPO +
grup-duyarli sigmoid kalibrasyon.

Sizinti onleme (odev 20. bolum):
- Tum onisleme ve MRMR YALNIZCA egitim katmaninda fit edilir.
- Capraz dogrulama gruplari hasta (patient_uid) bazlidir; ayni hasta birden
  fazla katmana DUSEMEZ (StratifiedGroupKFold groups=patient_uid).
- Kalibrasyon yalnizca egitim verisiyle, grup-duyarli capraz tahminlerle yapilir.

HIZLANDIRMA: Optuna ic-CV'sinde onisleme + MRMR siralamasi model
hiperparametrelerinden BAGIMSIZDIR. Bu nedenle her ic katman icin bir KEZ
hesaplanir; trial'lar yalnizca MRMR k degerini ve model parametrelerini degistirir.
Bu, ~15 saatlik calismayi ~1 saate indirir.
"""
from __future__ import annotations
import numpy as np
import optuna
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score

from ayarlar import (
    LOW_VARIANCE_THRESHOLD, CORRELATION_THRESHOLD, RANDOM_STATE,
    INNER_FOLDS, MRMR_K_MIN, MRMR_K_MAX,
)
from onisleme import InfReplacer, CorrelationFilter, MRMRSelector
from modeller import build_model, suggest_params

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ----------------------------------------------------------------------------
# Pipeline kurucular
# ----------------------------------------------------------------------------
def build_preprocessor() -> Pipeline:
    """Onisleme zinciri — workflow.png'deki sira ile birebir:
    Median imputation -> Low-variance filtering -> Robust scaling -> High-correlation filtering.

    Not: Korelasyon filtresi olceklemeden ETKILENMEZ (Pearson r, afin donusume
    duyarsizdir), bu nedenle scale<->corr sirasi sonucu degistirmez; yine de seffaflik
    icin sema sirasi korunmustur.
    """
    return Pipeline([
        ("inf", InfReplacer()),
        ("impute", SimpleImputer(strategy="median")),
        ("lowvar", VarianceThreshold(LOW_VARIANCE_THRESHOLD)),
        ("scale", RobustScaler()),
        ("corr", CorrelationFilter(CORRELATION_THRESHOLD)),
    ])


def build_full_pipeline(model_name: str, params: dict, k: int) -> Pipeline:
    """Onisleme + MRMR(k) + model -> tam tahmin pipeline'i."""
    pre = build_preprocessor()
    steps = list(pre.steps) + [
        ("mrmr", MRMRSelector(k=k, random_state=RANDOM_STATE)),
        ("model", build_model(model_name, params)),
    ]
    return Pipeline(steps)


# ----------------------------------------------------------------------------
# Optuna ile hiperparametre + MRMR-k optimizasyonu
# ----------------------------------------------------------------------------
def _precompute_inner_folds(X, y, groups):
    """Her ic-CV katmani icin onisleme + MRMR siralamasini BIR KEZ hesaplar."""
    sgkf = StratifiedGroupKFold(n_splits=INNER_FOLDS, shuffle=True,
                                random_state=RANDOM_STATE)
    folds = []
    for tr, va in sgkf.split(X, y, groups):
        pre = build_preprocessor().fit(X[tr], y[tr])
        Xt_tr = pre.transform(X[tr])
        Xt_va = pre.transform(X[va])
        max_k = min(MRMR_K_MAX, Xt_tr.shape[1])
        mrmr = MRMRSelector(k=max_k, random_state=RANDOM_STATE).fit(Xt_tr, y[tr])
        folds.append((Xt_tr, y[tr], Xt_va, y[va], mrmr.ordered_idx_))
    return folds


def optimize_model(model_name: str, X, y, groups, n_trials: int):
    """Optuna (TPE) ile model + MRMR-k optimizasyonu. Amac: ortalama ic-CV macro-F1."""
    folds = _precompute_inner_folds(X, y, groups)
    max_k = min(MRMR_K_MAX, min(f[0].shape[1] for f in folds))
    k_low = min(MRMR_K_MIN, max_k)

    def objective(trial):
        params = suggest_params(model_name, trial)
        k = trial.suggest_int("mrmr_k", k_low, max_k)
        scores = []
        for Xt_tr, y_tr, Xt_va, y_va, order in folds:
            # MRMR ile secilen ilk k ozellik. SIRALI (sorted) indeks kullanilir:
            # gercek pipeline'daki MRMRSelector de selected_idx_=sorted(...) dondurur.
            # Boylece sutun sirasi ozdes olur ve RF/ET/GB'deki rastgele ozellik
            # alt-orneklemesi dahil sonuc, tam pipeline ile BIREBIR ayni cikar.
            cols = np.sort(order[:k])
            model = build_model(model_name, params)
            model.fit(Xt_tr[:, cols], y_tr)
            pred = model.predict(Xt_va[:, cols])
            scores.append(f1_score(y_va, pred, average="macro", zero_division=0))
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = dict(study.best_params)
    k = int(best.pop("mrmr_k"))
    return best, k, float(study.best_value)


# ----------------------------------------------------------------------------
# Grup-duyarli sigmoid kalibrasyon
# ----------------------------------------------------------------------------
def fit_calibrated(model_name: str, params: dict, k: int, X, y, groups):
    """Tam pipeline'i grup-duyarli sigmoid kalibrasyonla egitir.

    ensemble=False: temel model TUM egitim verisinde fit edilir; sigmoid
    kalibratoru grup-duyarli capraz tahminlerle ogrenilir (sizinti yok).
    """
    pipe = build_full_pipeline(model_name, params, k)
    sgkf = StratifiedGroupKFold(n_splits=INNER_FOLDS, shuffle=True,
                                random_state=RANDOM_STATE)
    splits = list(sgkf.split(X, y, groups))
    cal = CalibratedClassifierCV(pipe, method="sigmoid", cv=splits, ensemble=False)
    cal.fit(X, y)
    return cal


def predict_proba_pos(estimator, X) -> np.ndarray:
    """Pozitif sinif (Papilodem=1) olasiligini dondurur."""
    proba = estimator.predict_proba(X)
    return proba[:, 1]


# ----------------------------------------------------------------------------
# Secilen ozelliklerin orijinal isimlerini cikarma (feature stability icin)
# ----------------------------------------------------------------------------
def get_selected_feature_names(fitted_pipeline: Pipeline, feature_names: list[str]):
    """Fit edilmis pipeline'dan MRMR'in sectigi ORIJINAL ozellik isimlerini cozer."""
    feature_names = np.asarray(feature_names)
    lowvar = fitted_pipeline.named_steps["lowvar"]
    corr = fitted_pipeline.named_steps["corr"]
    mrmr = fitted_pipeline.named_steps["mrmr"]

    idx_lowvar = lowvar.get_support(indices=True)          # 746 -> low-var sonrasi
    idx_corr = idx_lowvar[corr.get_support()]              # -> korelasyon sonrasi
    idx_final = idx_corr[mrmr.selected_idx_]               # -> MRMR sonrasi
    return list(feature_names[idx_final])


def extract_base_pipeline(calibrated):
    """CalibratedClassifierCV (ensemble=False) icinden fit edilmis pipeline'i alir."""
    cc = calibrated.calibrated_classifiers_[0]
    # sklecikleme surumune gore farkli oznitelik adlari olabilir
    for attr in ("estimator", "base_estimator"):
        est = getattr(cc, attr, None)
        if est is not None:
            return est
    raise AttributeError("Kalibre edilmis pipeline cikarilamadi.")
