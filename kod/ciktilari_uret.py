"""
Deney bittikten sonra tum ciktilari dogru sirada uretir:
  1. EDA tablolari + figurleri
  2. Istatistiksel analiz + sonuc tablolari + feature stability
  3. Zorunlu grafikler
  4. Akademik PDF rapor
  5. Jupyter Notebook (.ipynb)

Sira onemlidir: rapor, analiz tablolarini ve grafikleri okur.
"""
from __future__ import annotations
import os
import pandas as pd
from ayarlar import ARTIFACT_DIR


def _check_artifacts():
    need = ["patient_metrics.csv", "sample_metrics.csv", "configs.csv",
            "test_predictions.csv", "feature_selections.json", "run_meta.json"]
    missing = [f for f in need if not os.path.exists(os.path.join(ARTIFACT_DIR, f))]
    if missing:
        raise FileNotFoundError(f"Eksik artifact'lar: {missing}. Once deney_calistir.py calistirin.")
    pm = pd.read_csv(os.path.join(ARTIFACT_DIR, "patient_metrics.csv"))
    print(f"Artifact'lar mevcut. Tamamlanan split: {pm.split.nunique()}, "
          f"model: {sorted(pm.model.unique())}")


def main():
    _check_artifacts()
    print("\n[1/6] Kesifsel analiz ...");       import kesifsel_analiz;  kesifsel_analiz.main()
    print("\n[2/6] Hizlandirma dogrulama ..."); import kestirme_dogrula; kestirme_dogrula.main()
    print("\n[3/6] Analiz ...");                import analiz;           analiz.main()
    print("\n[4/6] Grafikler ...");             import grafik_uret;      grafik_uret.main()
    print("\n[5/6] PDF rapor ...");             import rapor_uret;       rapor_uret.build()
    print("\n[6/6] Notebook ...");              import notebook_uret;    notebook_uret.build()
    print("\n=== TUM CIKTILAR HAZIR ===")


if __name__ == "__main__":
    main()
