"""
Teslim icin kapsamli Jupyter Notebook uretir (nbformat ile programatik).

Notebook, tum pipeline'i aciklar; veriyi yukler, EDA gosterir, metodolojiyi anlatir,
onceden hesaplanmis deney ciktilarini yukleyip tablolari/grafikleri sergiler ve
ek gorev cevaplarini sunar. Tam deneyi yeniden calistirmak icin isaretli (opsiyonel)
bir hucre icerir (~1 saat).
"""
from __future__ import annotations
import os
import nbformat as nbf
from ayarlar import PROJECT_ROOT, NOTEBOOK_DIR

NB_PATH = os.path.join(NOTEBOOK_DIR, "radyomik_papilodem_analizi.ipynb")


def md(t): return nbf.v4.new_markdown_cell(t)
def code(t): return nbf.v4.new_code_cell(t)


def build():
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(md(
        "# Radyomik Verilerle Papilödem Sınıflandırması\n"
        "### Yapay Zeka Dersi — Final Projesi\n\n"
        "Bu benim final ödevim. Amacım, radyomik özellikleri kullanarak bir örneğin **Normal mi "
        "yoksa Papilödem mi** olduğunu tahmin etmek (Normal=0, Papilödem=1). Bu notebook'ta "
        "yaptığım her adımı sırayla gösteriyorum: veriyi yükleme, keşif, model kurma ve sonuçlar.\n\n"
        "En çok dikkat ettiğim şey **veri sızıntısı olmaması** ve bölmeleri **hasta bazında** "
        "yapmak oldu. Pipeline'ı ödevde verilen `radiomics_classification_workflow` şemasına "
        "uygun kurdum."))

    cells.append(md("## 0. Kurulum"))
    cells.append(code(
        "import sys, os, json\n"
        "sys.path.append(os.path.join('..', 'kod'))\n"
        "import numpy as np, pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "from IPython.display import Image, display\n"
        "pd.set_option('display.max_columns', 50)\n"
        "ART = os.path.join('..', 'ciktilar', 'ham_sonuclar')\n"
        "TAB = os.path.join('..', 'ciktilar', 'tablolar')\n"
        "FIG = os.path.join('..', 'ciktilar', 'grafikler')\n"
        "print('Hazır.')"))

    cells.append(md(
        "## 1. Veriyi Yükleme ve Hasta Numarası Sorununu Çözme\n\n"
        "**Önemli nokta:** İki dosyada da hastalar 1'den numaralanmış (Normal 1–48, Papilödem "
        "1–21), yani numaralar çakışıyor. Direkt birleştirsem 'Normal 5' ile 'Papilödem 5' aynı "
        "kişi sanılırdı. Bunu önlemek için herkese benzersiz bir kimlik veriyorum (N_5, P_5 "
        "gibi); yoksa bölme bozulur ve veri sızıntısı olur."))
    cells.append(code(
        "from veri_hazirlik import load_dataset, get_feature_columns, patient_table, split_X_y_groups\n"
        "df = load_dataset()\n"
        "feats = get_feature_columns(df)\n"
        "print('Birleşik veri:', df.shape, '| Öznitelik:', len(feats), '| Hasta:', df['patient_uid'].nunique())\n"
        "df[['PatientIndex','SideStandard','label','patient_uid']].head()"))

    cells.append(md("## 2. Keşifsel Veri Analizi (EDA)"))
    cells.append(code(
        "import kesifsel_analiz\n"
        "summary = kesifsel_analiz.dataset_summary(df)\n"
        "summary"))
    cells.append(code(
        "kesifsel_analiz.fig_class_distribution(df); kesifsel_analiz.fig_samples_per_patient(df); kesifsel_analiz.fig_feature_correlation(df)\n"
        "for f in ['eda_class_distribution.png','eda_samples_per_patient.png','eda_feature_correlation.png']:\n"
        "    display(Image(os.path.join(FIG, f)))"))

    cells.append(md(
        "## 3. Yöntem ve Sızıntıyı Önleme\n\n"
        "Hastaları **%70 eğitim / %10 doğrulama / %20 test** olarak, sınıfa göre dengeli biçimde "
        "böldüm ve bunu 20 kez tekrarladım. Hiçbir hasta birden fazla gruba düşmüyor. Dikkat "
        "ettiğim noktalar:\n\n"
        "- **Veri temizleme** (eksikleri doldur → düşük-varyansı at → korelasyon>0.95 olanı at → "
        "RobustScaler) ve **MRMR** özellik seçimini sadece eğitim verisiyle öğreniyorum.\n"
        "- İç çapraz doğrulamayı hasta bazında yapıyorum (**StratifiedGroupKFold**).\n"
        "- **Optuna** (TPE, 50 deneme, hedef = Macro-F1) ile ayarları ve k'yı optimize ettim.\n"
        "- **Sigmoid kalibrasyonu** sadece eğitim verisiyle yaptım.\n"
        "- **Eşik** ve **hasta birleştirme** stratejisini sadece doğrulama setinde seçtim.\n"
        "- **Test** setini yalnızca en sonda kullandım.\n"
        "- Modeller: LR, SVM, RF, ET, GB, KNN + RF/ET/GB **soft-voting ensemble**."))
    cells.append(code(
        "display(Image(os.path.join('..', 'radiomics_classification_workflow.png')))"))

    cells.append(md(
        "### 3.1 Hızlandırma Doğru mu? (Kontrol)\n\n"
        "Optuna sırasında temizleme ve MRMR model ayarlarına bağlı olmadığı için her parça için "
        "**bir kez** hesaplıyorum (yaklaşık 18.000 yerine 360 MRMR hesabı). Bu sayede ~1 saatte "
        "bitiyor. Özellikleri sıralı verdiğim için sonuç tam pipeline ile **birebir aynı** "
        "çıkıyor. Aşağıdaki tablo bunu gösteriyor (en büyük fark = 0). Üretmek için: "
        "`python kod/kestirme_dogrula.py`."))
    cells.append(code(
        "import os, pandas as pd\n"
        "vp = os.path.join(TAB, 'shortcut_verification.csv')\n"
        "pd.read_csv(vp) if os.path.exists(vp) else 'kestirme_dogrula.py henuz calistirilmadi'"))

    cells.append(md(
        "## 4. Deneyi Çalıştırma\n\n"
        "Tam deney (20 tekrar × 6 model × Optuna) yaklaşık **1 saat** sürüyor. Aşağıdaki hücre "
        "isteğe bağlı; ben zaten hesaplanmış sonuçları yüklüyorum. Sıfırdan çalıştırmak için "
        "terminalde `python kod/deney_calistir.py`, hızlı denemek için "
        "`SMOKE_TEST=1 python kod/deney_calistir.py` yazılabilir."))
    cells.append(code(
        "# OPSIYONEL — tam deneyi yeniden calistirir (~1 saat). Calistirmak icin yorumu kaldirin.\n"
        "# import deney_calistir; deney_calistir.main()"))

    cells.append(md("## 5. Sonuçlar — Özet Tablolar"))
    cells.append(code(
        "pd.read_csv(os.path.join(TAB, 'results_example_table.csv'))"))
    cells.append(code(
        "print('Hasta seviyesi (ortalama ± std):')\n"
        "display(pd.read_csv(os.path.join(TAB, 'results_patient_level.csv')))\n"
        "print('Örnek seviyesi (ortalama ± std):')\n"
        "display(pd.read_csv(os.path.join(TAB, 'results_sample_level.csv')))"))

    cells.append(md("## 6. Zorunlu Grafikler"))
    cells.append(code(
        "for f in ['model_comparison.png','roc_curve.png','pr_curve.png','confusion_matrix.png',\n"
        "          'calibration_curve.png','feature_importance.png']:\n"
        "    display(Image(os.path.join(FIG, f)))"))

    cells.append(md("## 7. İstatistiksel Analiz (Friedman, Wilcoxon, Bonferroni)"))
    cells.append(code(
        "pd.read_csv(os.path.join(TAB, 'statistical_tests.csv'))"))

    cells.append(md("## 8. Özellik Kararlılığı (Feature Stability) ve Agregasyon Kullanımı"))
    cells.append(code(
        "display(pd.read_csv(os.path.join(TAB, 'feature_stability.csv')))\n"
        "display(pd.read_csv(os.path.join(TAB, 'top_features.csv')).head(10))\n"
        "display(pd.read_csv(os.path.join(TAB, 'aggregation_usage.csv')))"))

    cells.append(md("## 9. Ek Görevlerin Cevapları (Madde 21)"))
    cells.append(code(
        "with open(os.path.join(TAB, 'ek_gorevler_answers.json')) as f:\n"
        "    ans = json.load(f)\n"
        "print(json.dumps(ans, indent=2, ensure_ascii=False))"))

    cells.append(md(
        "## 10. Sonuç\n\n"
        "Bu ödevde veri sızıntısı olmayan, hasta bazında bölünen, kalibre edilmiş ve istatistik "
        "testleriyle karşılaştırılmış bir makine öğrenmesi pipeline'ı yaptım. En kritik kısım, "
        "hasta numarası çakışmasını çözen benzersiz kimlik ve hasta bazlı bölme oldu. Daha "
        "ayrıntılı anlatım ve kaynakça için PDF rapora bakılabilir "
        "(`rapor/Final_Rapor_Radyomik_Papilodem.pdf`)."))

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print("Notebook olusturuldu:", NB_PATH)


if __name__ == "__main__":
    build()
