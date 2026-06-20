"""
Veri yukleme ve hazirlama.

KRITIK NOKTA — Hasta kimligi cakismasi:
    normal_radiomics.csv  -> PatientIndex 1..48
    papilodem_radiomics.csv -> PatientIndex 1..21
Iki dosya da hastalari 1'den baslatir; 1..21 araligi HER IKI dosyada da bulunur.
Dosyalar dogrudan birlestirilirse "Normal hasta 5" ile "Papilodem hasta 5" ayni
hasta sanilir -> hasta-seviyesi bolme bozulur ve agir veri sizintisi olusur.
Cozum: birlestirmeden ONCE sinif onekli GLOBAL benzersiz kimlik (patient_uid) uretmek.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from ayarlar import (
    NORMAL_CSV, PAPIL_CSV, PATIENT_COL, SIDE_COL, LABEL_COL, GROUP_COL,
)


def load_dataset() -> pd.DataFrame:
    """Iki radyomik CSV'yi yukler, etiketler ve global benzersiz hasta kimligi atar."""
    normal = pd.read_csv(NORMAL_CSV)
    papil = pd.read_csv(PAPIL_CSV)

    # Meta sutunlari tek seferde ekle (DataFrame parcalanmasini onlemek icin)
    normal = normal.assign(
        **{LABEL_COL: 0, GROUP_COL: "N_" + normal[PATIENT_COL].astype(str)}
    )
    papil = papil.assign(
        **{LABEL_COL: 1, GROUP_COL: "P_" + papil[PATIENT_COL].astype(str)}
    )

    df = pd.concat([normal, papil], ignore_index=True)

    # Cakisma kontrolu (savunmaci): uid bazinda her hasta tek sinifa ait olmali
    chk = df.groupby(GROUP_COL)[LABEL_COL].nunique()
    assert (chk == 1).all(), "patient_uid birden fazla sinifa ait — kimlik uretimi hatali!"

    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Yalnizca radyomik ozellik sutunlari (Feature_XXXX). Meta sutunlar haric."""
    return [c for c in df.columns if c.startswith("Feature_")]


def split_X_y_groups(df: pd.DataFrame):
    """Modelleme icin X (ozellikler), y (etiket), groups (hasta uid) dondurur."""
    feats = get_feature_columns(df)
    X = df[feats].to_numpy(dtype=float)
    y = df[LABEL_COL].to_numpy(dtype=int)
    groups = df[GROUP_COL].to_numpy()
    return X, y, groups, feats


def patient_table(df: pd.DataFrame) -> pd.DataFrame:
    """Hasta (uid) seviyesinde sinif tablosu — hasta-seviyesi bolme icin."""
    return (
        df.groupby(GROUP_COL)[LABEL_COL]
        .first()
        .reset_index()
        .rename(columns={LABEL_COL: "patient_label"})
    )


if __name__ == "__main__":
    d = load_dataset()
    feats = get_feature_columns(d)
    print("Birlesik sekil:", d.shape)
    print("Ozellik sayisi:", len(feats))
    print("Hasta (uid) sayisi:", d[GROUP_COL].nunique())
    print("Sinif dagilimi (ornek):", d[LABEL_COL].value_counts().to_dict())
    pt = patient_table(d)
    print("Sinif dagilimi (hasta):", pt.patient_label.value_counts().to_dict())
    print("Ornek/hasta:", d.groupby(GROUP_COL).size().value_counts().to_dict())
