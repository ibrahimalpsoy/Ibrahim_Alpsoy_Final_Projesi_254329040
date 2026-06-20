"""
Model fabrikasi ve Optuna hiperparametre arama uzaylari.

Odev 7. bolum modelleri:
    LR  -> Logistic Regression
    SVM -> RBF cekirdekli Support Vector Machine (probability=True, kalibrasyon icin)
    RF  -> Random Forest
    ET  -> Extra Trees
    GB  -> Gradient Boosting
    KNN -> K-Nearest Neighbors

Dengesiz siniflar (~2.3:1) icin destekleyen modellerde class_weight="balanced".
"""
from __future__ import annotations
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
)
from sklearn.neighbors import KNeighborsClassifier

from ayarlar import RANDOM_STATE

MODEL_NAMES = ["LR", "SVM", "RF", "ET", "GB", "KNN"]
MODEL_LABELS = {
    "LR": "Logistic Regression",
    "SVM": "SVM (RBF)",
    "RF": "Random Forest",
    "ET": "Extra Trees",
    "GB": "Gradient Boosting",
    "KNN": "K-Nearest Neighbors",
}


def build_model(name: str, params: dict | None = None):
    """Verilen hiperparametrelerle model nesnesi olusturur."""
    params = dict(params or {})
    rs = RANDOM_STATE
    if name == "LR":
        return LogisticRegression(
            max_iter=5000, class_weight="balanced", random_state=rs, **params
        )
    if name == "SVM":
        return SVC(
            kernel="rbf", probability=True, class_weight="balanced",
            random_state=rs, **params,
        )
    if name == "RF":
        return RandomForestClassifier(
            class_weight="balanced", random_state=rs, n_jobs=1, **params
        )
    if name == "ET":
        return ExtraTreesClassifier(
            class_weight="balanced", random_state=rs, n_jobs=1, **params
        )
    if name == "GB":
        return GradientBoostingClassifier(random_state=rs, **params)
    if name == "KNN":
        return KNeighborsClassifier(**params)
    raise ValueError(f"Bilinmeyen model: {name}")


def suggest_params(name: str, trial) -> dict:
    """Optuna trial icin model hiperparametre onerileri."""
    if name == "LR":
        return {
            "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
            "penalty": "l2",
            "solver": "lbfgs",
        }
    if name == "SVM":
        return {
            "C": trial.suggest_float("C", 1e-2, 1e2, log=True),
            "gamma": trial.suggest_float("gamma", 1e-4, 1e1, log=True),
        }
    if name == "RF":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 16),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        }
    if name == "ET":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 16),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        }
    if name == "GB":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 1e-2, 3e-1, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        }
    if name == "KNN":
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, 25),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "p": trial.suggest_categorical("p", [1, 2]),
        }
    raise ValueError(f"Bilinmeyen model: {name}")
