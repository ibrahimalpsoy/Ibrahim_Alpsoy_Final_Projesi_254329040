"""
Leakage-safe (sizinti onleyen) onisleme transformer'lari.

Tum transformer'lar scikit-learn API'sine (fit/transform) uyumludur ve bir
Pipeline icine yerlestirilir. Boylece capraz dogrulamanin HER katmaninda
SADECE egitim verisi uzerinde fit edilir; dogrulama/test verisine yalnizca
transform uygulanir (odev: "On isleme yalnizca egitim verisinde fit edilmelidir").

Pipeline sirasi (odev 5. bolum + workflow):
    1. SimpleImputer(strategy="median")  -> eksik veri tamamlama
    2. VarianceThreshold                  -> dusuk varyansli ozellik eleme
    3. CorrelationFilter(0.95)            -> yuksek korelasyonlu ozellik eleme
    4. RobustScaler                       -> olcekleme
    5. MRMRSelector(k)                    -> MRMR ozellik secimi
"""
from __future__ import annotations
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif


class InfReplacer(BaseEstimator, TransformerMixin):
    """Sonsuz (+/-inf) degerleri NaN'a cevirir; sonraki median imputer doldurur.

    Radyomik ozelliklerde (orn. oran/sekil ozellikleri) inf olusabilir. Imputer
    inf'i tanimaz, bu yuzden once NaN'a ceviririz. Stateless: fit veri ogrenmez,
    bu nedenle sizinti riski yoktur.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.where(np.isinf(X), np.nan, X)


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Pearson |r| > threshold olan ozellik ciftlerinden birini eler.

    Yuksek korelasyonlu ciftlerde, daha sonra gelen (indeksi buyuk) ozellik atilir.
    Yalnizca egitim verisi uzerinde fit edilir.
    """

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        n_features = X.shape[1]
        # Sabit sutunlar korelasyon hesabinda NaN uretir; onlari guvenli kabul et
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.corrcoef(X, rowvar=False)
        corr = np.abs(np.nan_to_num(corr, nan=0.0))
        upper = np.triu(np.ones((n_features, n_features), dtype=bool), k=1)
        to_drop = set()
        # Sutun sutun: daha onceki bir sutunla yuksek korelasyonluysa at
        for j in range(n_features):
            if j in to_drop:
                continue
            high = np.where(upper[:, j] & (corr[:, j] > self.threshold))[0]
            if high.size > 0:
                to_drop.add(j)
        self.support_ = np.array([i not in to_drop for i in range(n_features)])
        self.n_features_in_ = n_features
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return X[:, self.support_]

    def get_support(self, indices: bool = False):
        return np.where(self.support_)[0] if indices else self.support_


class MRMRSelector(BaseEstimator, TransformerMixin):
    """MRMR (Minimum Redundancy Maximum Relevance) ozellik secimi.

    workflow.png ile tutarli varyant:
        Relevance  -> Mutual Information  (mutual_info_classif)
        Redundancy -> ortalama mutlak Pearson korelasyonu

    Greedy secim:
        skor(f) = relevance(f) - mean_{s in secili} |corr(f, s)|
    Ilk ozellik en yuksek relevance'a gore secilir; sonrakiler skoru
    maksimize edecek sekilde tek tek eklenir.

    Yalnizca egitim verisi uzerinde fit edilir (sizinti yok).
    """

    def __init__(self, k: int = 20, random_state: int = 42):
        self.k = k
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n_features = X.shape[1]
        k = int(min(self.k, n_features))

        # Relevance: mutual information (her ozellik ile hedef arasinda)
        relevance = mutual_info_classif(
            X, y, discrete_features=False, random_state=self.random_state
        )

        # Korelasyon matrisi (redundancy icin)
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.corrcoef(X, rowvar=False)
        corr = np.abs(np.nan_to_num(corr, nan=0.0))

        selected: list[int] = []
        candidates = list(range(n_features))

        # 1. ozellik: en yuksek relevance
        first = int(np.argmax(relevance))
        selected.append(first)
        candidates.remove(first)

        # Kalan ozellikleri greedy ekle
        while len(selected) < k and candidates:
            best_score = -np.inf
            best_feat = candidates[0]
            for f in candidates:
                redundancy = np.mean(corr[f, selected])
                score = relevance[f] - redundancy
                if score > best_score:
                    best_score = score
                    best_feat = f
            selected.append(best_feat)
            candidates.remove(best_feat)

        # ordered_idx_: greedy SECIM SIRASI (ilk eklenen en onemli).
        # Optuna'da farkli k degerleri bu siralamanin on-ekini alarak test edilir.
        self.ordered_idx_ = np.array(selected)
        self.selected_idx_ = np.array(sorted(selected))
        self.relevance_ = relevance
        self.n_features_in_ = n_features
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return X[:, self.selected_idx_]

    def get_support(self, indices: bool = False):
        if indices:
            return self.selected_idx_
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.selected_idx_] = True
        return mask
