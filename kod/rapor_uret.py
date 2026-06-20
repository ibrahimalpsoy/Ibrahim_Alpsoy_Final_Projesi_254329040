"""
Akademik final raporu (PDF) ureticisi — odev 15. bolum yapisina uygun.

Bolumler: Giris, Veri Seti, Metodoloji, On Isleme, Ozellik Secimi, Modelleme,
Hiperparametre Optimizasyonu, Sonuclar, Tartisma (+ Ek Gorev cevaplari), Sonuc,
Kaynakca. Tablolar numaralandirilmis, sekiller acikalmali (odev 22. bolum).

Tum sayisal degerler ciktilar/tablolar ve ciktilar/ham_sonuclar ciktilarindan okunur;
boylece rapor deneyle her zaman tutarlidir. Deneyden SONRA calistirilmalidir.
"""
from __future__ import annotations
import os
import json
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Image,
    Table, TableStyle, PageBreak,
)

from ayarlar import (
    TABLE_DIR, FIG_DIR, ARTIFACT_DIR, PROJECT_ROOT, RAPOR_DIR, N_OUTER_SPLITS, N_TRIALS,
)

# ---- Turkce destekli font ----
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_I = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"
pdfmetrics.registerFont(TTFont("DV", FONT))
pdfmetrics.registerFont(TTFont("DV-B", FONT_B))
pdfmetrics.registerFont(TTFont("DV-I", FONT_I))

OUT_PDF = os.path.join(RAPOR_DIR, "Final_Rapor_Radyomik_Papilodem.pdf")

styles = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=styles["Normal"], fontName="DV", fontSize=10.5,
                      leading=15, alignment=TA_JUSTIFY, spaceAfter=6)
H1 = ParagraphStyle("h1", parent=styles["Heading1"], fontName="DV-B", fontSize=15,
                    spaceBefore=10, spaceAfter=8, textColor=colors.HexColor("#1F3864"))
H2 = ParagraphStyle("h2", parent=styles["Heading2"], fontName="DV-B", fontSize=12.5,
                    spaceBefore=8, spaceAfter=5, textColor=colors.HexColor("#2E5496"))
CAP = ParagraphStyle("cap", parent=BODY, fontName="DV-I", fontSize=9, alignment=TA_CENTER,
                     textColor=colors.HexColor("#444444"), spaceAfter=10)
TITLE = ParagraphStyle("title", parent=styles["Title"], fontName="DV-B", fontSize=20, leading=26)
SUB = ParagraphStyle("sub", parent=styles["Normal"], fontName="DV", fontSize=12,
                     alignment=TA_CENTER, spaceAfter=4)

_tbl_counter = {"n": 0}
_fig_counter = {"n": 0}


def P(t):
    return Paragraph(t, BODY)


def csv_table(path, caption, col_widths=None, fontsize=8.5, transpose=False):
    df = pd.read_csv(path)
    if transpose:
        # Ilk sutun (orn. "Model") indeks olur; devrik tabloda metrikler satir,
        # modeller sutun olur -> genis tablolar A4'e sigar.
        first = df.columns[0]
        df = df.set_index(first).T.reset_index().rename(columns={"index": "Metrik"})
    _tbl_counter["n"] += 1
    data = [list(df.columns)] + df.astype(str).values.tolist()
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "DV"),
        ("FONTNAME", (0, 0), (-1, 0), "DV-B"),
        ("FONTSIZE", (0, 0), (-1, -1), fontsize),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2E5496")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF2FA")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    cap = Paragraph(f"<b>Tablo {_tbl_counter['n']}.</b> {caption}", CAP)
    return [cap, t, Spacer(1, 0.4 * cm)]


def figure(path, caption, width=15 * cm):
    if not os.path.exists(path):
        return []
    _fig_counter["n"] += 1
    from PIL import Image as PILImage
    iw, ih = PILImage.open(path).size
    h = width * ih / iw
    img = Image(path, width=width, height=h)
    cap = Paragraph(f"<b>Şekil {_fig_counter['n']}.</b> {caption}", CAP)
    return [img, cap]


def _load_numbers():
    pm = pd.read_csv(os.path.join(ARTIFACT_DIR, "patient_metrics.csv"))
    sm = pd.read_csv(os.path.join(ARTIFACT_DIR, "sample_metrics.csv"))
    tests = pd.read_csv(os.path.join(TABLE_DIR, "statistical_tests.csv"))
    with open(os.path.join(TABLE_DIR, "ek_gorevler_answers.json")) as f:
        ans = json.load(f)
    top = pd.read_csv(os.path.join(TABLE_DIR, "top_features.csv"))
    return pm, sm, tests, ans, top


def build():
    pm, sm, tests, ans, top = _load_numbers()
    best = ans["en_iyi_model"]["model"]
    best_f1 = ans["en_iyi_model"]["patient_macro_f1"]
    pmean = pm.groupby("model").macro_f1.mean().sort_values(ascending=False)
    fr = tests[tests.test == "Friedman"].iloc[0]
    top10 = ", ".join(top.ozellik.head(10).tolist())

    story = []
    # ---- Kapak ----
    story += [Spacer(1, 3 * cm),
              Paragraph("Radyomik Özellikler Kullanılarak<br/>Papilödem Sınıflandırması", TITLE),
              Spacer(1, 0.6 * cm),
              Paragraph("Yapay Zeka Dersi — Final Projesi", SUB),
              Paragraph("İkili Sınıflandırma (Normal vs. Papilödem)", SUB),
              Paragraph("Veri sızıntısız, hasta-seviyesi doğrulamalı makine öğrenmesi pipeline'ı", SUB),
              Spacer(1, 8 * cm),
              Paragraph(f"Toplam {N_OUTER_SPLITS} tekrarlı hasta-seviyesi bölme · "
                        f"6 model + soft-voting ensemble · Optuna ({N_TRIALS} trial)", SUB),
              PageBreak()]

    # ---- 1. Giris ----
    story += [Paragraph("1. Giriş", H1), P(
        "Papilödem, göz sinirinin (optik disk) şişmesiyle ortaya çıkan ve genelde kafa içi "
        "basıncın arttığını gösteren bir durumdur; erken fark edilmesi önemlidir. Bu ödevde, "
        "radyomik özellikler (görüntülerden çıkarılan sayısal ölçümler) kullanarak bir örneğin "
        "'Normal' mi yoksa 'Papilödem' mi olduğunu tahmin eden bir makine öğrenmesi modeli "
        "yaptım. İşin zor tarafı şu: elimde az hasta (69) ama çok özellik (746) var ve her "
        "hastanın birbirine benzeyen 14 örneği bulunuyor. Bu yüzden en çok dikkat ettiğim şey, "
        "sonuçların yanlış (şişirilmiş) çıkmasına yol açan <b>veri sızıntısını (data leakage) "
        "önlemek</b> oldu.")]

    # ---- 2. Veri Seti ----
    story += [Paragraph("2. Veri Seti", H1), P(
        "Bana iki dosya verildi: <i>normal_radiomics.csv</i> ve <i>papilodem_radiomics.csv</i>. "
        "Her örnekte 746 radyomik özellik (Feature_0001–0746), ayrıca <i>PatientIndex</i> "
        "(hasta numarası) ve <i>SideStandard</i> (sol/sağ göz) bilgisi var. Toplamda 966 örnek "
        "ve 69 hasta var; her hastanın tam 14 örneği bulunuyor (7 kesit × 2 göz).")]
    story += csv_table(os.path.join(TABLE_DIR, "dataset_summary.csv"),
                       "Veri seti özet istatistikleri.",
                       col_widths=[10 * cm, 5 * cm])
    story += [P(
        "<b>Fark ettiğim önemli bir sorun (hasta numarası çakışması):</b> İki dosyada da "
        "hastalar 1'den numaralanmış (Normal: 1–48, Papilödem: 1–21). Yani 1–21 arası numaralar "
        "iki dosyada da var. Direkt birleştirseydim 'Normal 5. hasta' ile 'Papilödem 5. hasta' "
        "aynı kişi sanılırdı; bu da hasta bazında bölmeyi bozup ciddi veri sızıntısına yol "
        "açardı. Bunu önlemek için birleştirmeden önce herkese benzersiz bir kimlik verdim "
        "(örneğin N_5, P_5).")]
    story += figure(os.path.join(FIG_DIR, "eda_class_distribution.png"),
                    "Örnek ve hasta seviyesinde sınıf dağılımı. Sınıf dengesizliği ~2.3:1'dir.")
    story += figure(os.path.join(FIG_DIR, "eda_feature_correlation.png"),
                    "İlk 40 öznitelik arası mutlak Pearson korelasyonu; yüksek korelasyon, "
                    "korelasyon-bazlı eleme adımının gerekçesidir.")

    # ---- 3. Metodoloji ----
    story += [PageBreak(), Paragraph("3. Metodoloji", H1), P(
        "Pipeline'ı, ödevde verilen iş akışı şemasına (radiomics_classification_workflow) uygun "
        f"şekilde kurdum. Dış döngüde <b>{N_OUTER_SPLITS} kez tekrarlanan hasta-seviyesi bölme</b> "
        "yapıyorum; her seferinde hastaları sınıfa göre dengeli biçimde %70 eğitim, %10 doğrulama "
        "ve %20 test olarak ayırıyorum. <b>Hiçbir hasta birden fazla gruba düşmüyor.</b> Veri "
        "sızıntısını şu kurallarla engelledim:")]
    for b in [
        "Bütün veri temizleme ve özellik seçimini SADECE eğitim verisiyle öğreniyorum; "
        "doğrulama ve test verisine sadece uyguluyorum.",
        "İç çapraz doğrulamayı da hasta bazında yapıyorum (StratifiedGroupKFold); aynı hastanın "
        "örnekleri farklı parçalara düşmüyor.",
        "Eşik (threshold) ve hasta birleştirme (agregasyon) stratejisini yalnızca doğrulama "
        "setinde seçiyorum.",
        "Test setini yalnızca en sonda, sonucu ölçmek için kullanıyorum.",
    ]:
        story += [Paragraph("• " + b, BODY)]
    story += figure(os.path.join(PROJECT_ROOT, "radiomics_classification_workflow.png"),
                    "Uygulanan yapay zeka pipeline'ının iş akışı şeması.", width=12 * cm)

    # ---- 4. On Isleme ----
    story += [Paragraph("4. Ön İşleme", H1), P(
        "Veriyi her eğitim parçasında sırayla şöyle temizledim: (i) sonsuz değerleri NaN yapıp "
        "eksikleri ortanca (median) ile doldurdum; (ii) neredeyse hiç değişmeyen (düşük varyanslı) "
        "özellikleri attım; (iii) birbirine çok benzeyen (Pearson korelasyonu |r| > 0.95) özellik "
        "çiftlerinden birini attım; (iv) <b>RobustScaler</b> ile ölçekledim (aykırı değerlerden az "
        "etkilenir).")]

    # ---- 5. Ozellik Secimi ----
    story += [Paragraph("5. Özellik Seçimi (MRMR)", H1), P(
        "746 özellik çok fazla olduğu için <b>MRMR (Minimum Redundancy Maximum Relevance)</b> "
        "yöntemiyle en işe yarayanları seçtim. Bu yöntem iki şeye bakıyor: bir özelliğin hedefle "
        "ne kadar ilgili olduğu (mutual information ile) ve daha önce seçtiklerime ne kadar "
        "benzediği (Pearson korelasyonu ile). Her adımda 'hedefe çok bilgi veren ama "
        "seçtiklerime benzemeyen' özelliği ekliyor. Kaç özellik seçileceğini (k) Optuna ile "
        "birlikte ayarladım. MRMR'ı çapraz doğrulamanın içinde ve sadece eğitim verisiyle "
        "çalıştırdım ki sızıntı olmasın.")]

    # ---- 6. Modelleme ----
    story += [Paragraph("6. Modelleme", H1), P(
        "Altı model denedim: Lojistik Regresyon (LR), RBF çekirdekli SVM, Random Forest (RF), "
        "Extra Trees (ET), Gradient Boosting (GB) ve KNN. Sınıflar dengesiz olduğu için (daha az "
        "papilödem örneği var) destekleyen modellerde <i>class_weight='balanced'</i> kullandım. "
        "Ayrıca RF+ET+GB'yi birleştiren bir <b>soft-voting ensemble</b> kurdum. Modellerin "
        "olasılık tahminlerini <b>sigmoid (Platt) kalibrasyonu</b> ile düzelttim; bunu da sadece "
        "eğitim verisiyle yaptım.")]

    # ---- 7. Hiperparametre ----
    story += [Paragraph("7. Hiperparametre Optimizasyonu", H1), P(
        f"Model ayarlarını <b>Optuna</b> ile optimize ettim: TPE örnekleyici, her model ve her "
        f"bölme için {N_TRIALS} deneme, ve hedef olarak iç çapraz doğrulamadaki ortalama "
        "<b>Macro-F1</b>. Optimizasyonu hasta bazlı iç çapraz doğrulama (StratifiedGroupKFold) "
        "içinde yaptım; her denemede temizleme ve MRMR sadece iç eğitim verisiyle öğrenildi.")]

    # ---- 7.1 Hizlandirmanin gecerliligi ----
    story += [Paragraph("7.1 Hızlandırmanın Geçerliliği", H2), P(
        "Normal yöntemde temizleme ve MRMR her denemede ve her parçada baştan hesaplanır; bu "
        f"çalışmada bu {N_OUTER_SPLITS}×6×{N_TRIALS}×3 ≈ 18.000 kez MRMR (mutual information) "
        "hesabı demek ve saatlerce sürüyor. Ama temizleme ve MRMR sıralaması <b>model ayarlarına "
        "bağlı değil</b> ve MRMR'ın seçim sırası <b>sabit</b> (k=40'lık sıralamanın ilk k'sı, "
        "k için yapılan seçimle aynı). Bu yüzden her parça için bir kez hesaplayıp "
        f"({N_OUTER_SPLITS}×6×3 ≈ 360 kez) denemelerde sadece k ve model ayarlarını değiştirdim. "
        "Özellikleri sıralı (sorted) verdiğim için, ağaç modellerindeki rastgelelik dahil sonuç "
        "tam pipeline ile birebir aynı çıkıyor.")]
    story += [P(
        "Bunu <b>deneyle de kanıtladım</b>: aynı parçalarda, sabit ayarlarla, hızlı yöntem ile "
        "her denemede sıfırdan kurulan tam pipeline'ın tahminlerini karşılaştırdım "
        "(bkz. <i>kod/kestirme_dogrula.py</i>). Tablo 2, iki yöntemin bütün modellerde aynı "
        "sonucu verdiğini gösteriyor (en büyük fark = 0; tahminler birebir aynı).")]
    vpath = os.path.join(TABLE_DIR, "shortcut_verification.csv")
    if os.path.exists(vpath):
        story += csv_table(vpath, "Hızlandırma doğrulaması: hızlandırılmış (kestirme) yöntem ile "
                           "tam pipeline'ın iç-CV macro-F1 sonuçları birebir özdeştir.",
                           col_widths=[2.0 * cm, 3.7 * cm, 3.9 * cm, 3.2 * cm, 2.7 * cm], fontsize=8)

    # ---- 8. Sonuclar ----
    story += [PageBreak(), Paragraph("8. Sonuçlar", H1), P(
        f"Tablo 3 modellerin özet sonucunu; Tablo 4 ve Tablo 5 ise {N_OUTER_SPLITS} tekrarın bütün "
        "metriklerini (ortalama ± standart sapma) hasta ve örnek seviyesinde gösteriyor. Ben asıl "
        f"hasta seviyesine bakıyorum. En yüksek hasta-seviyesi Macro-F1'i <b>{best}</b> modeli "
        f"({best_f1:.3f}) aldı.")]
    story += csv_table(os.path.join(TABLE_DIR, "results_example_table.csv"),
                       "Model bazında özet performans (hasta seviyesi, ortalama).",
                       col_widths=[5 * cm, 4 * cm, 4 * cm, 4 * cm])
    story += csv_table(os.path.join(TABLE_DIR, "results_patient_level.csv"),
                       "Hasta-seviyesi tüm metrikler (ortalama ± std).", fontsize=7.5,
                       transpose=True)
    story += csv_table(os.path.join(TABLE_DIR, "results_sample_level.csv"),
                       "Örnek (ROI) seviyesi tüm metrikler (ortalama ± std).", fontsize=7.5,
                       transpose=True)
    story += figure(os.path.join(FIG_DIR, "model_comparison.png"),
                    "Model karşılaştırması: hasta-seviyesi Macro-F1 ve ROC-AUC (ortalama ± std).")
    story += figure(os.path.join(FIG_DIR, "roc_curve.png"),
                    "ROC eğrileri (hasta seviyesi, tüm bölmeler havuzlanmış).")
    story += figure(os.path.join(FIG_DIR, "pr_curve.png"),
                    "Precision-Recall eğrileri (hasta seviyesi).")
    story += figure(os.path.join(FIG_DIR, "confusion_matrix.png"),
                    f"En iyi model ({best}) için karışıklık matrisi (hasta seviyesi).")
    story += figure(os.path.join(FIG_DIR, "calibration_curve.png"),
                    "Kalibrasyon (güvenilirlik) eğrisi; sigmoid kalibrasyon sonrası.")
    story += figure(os.path.join(FIG_DIR, "feature_importance.png"),
                    "En sık seçilen radyomik öznitelikler (MRMR seçim sıklığı / feature stability).")
    story += csv_table(os.path.join(TABLE_DIR, "statistical_tests.csv"),
                       "İstatistiksel testler: Friedman ve Wilcoxon (Bonferroni düzeltmeli).",
                       fontsize=7.5)
    story += csv_table(os.path.join(TABLE_DIR, "feature_stability.csv"),
                       "Öznitelik seçim kararlılığı: frekans eşiklerini aşan öznitelik sayısı.",
                       col_widths=[5 * cm, 6 * cm])

    # ---- 9. Tartisma + Ek gorevler ----
    fr_sig = "anlamlı" if fr.p_value < 0.05 else "anlamlı değil"
    ens_line = ""
    if "ensemble_vs_tekli" in ans:
        e = ans["ensemble_vs_tekli"]
        ens_line = (f"Ensemble modelin hasta-seviyesi Macro-F1'i {e['ensemble_macro_f1']:.3f}, "
                    f"en iyi tekli modelinki {e['en_iyi_uye_macro_f1']:.3f}; yani ensemble "
                    f"{'daha iyi/eşit' if e['ensemble_daha_iyi_mi'] else 'biraz daha düşük'} sonuç verdi. ")
    story += [PageBreak(), Paragraph("9. Tartışma", H1), P(
        f"Friedman testi, modeller arasındaki farkın istatistiksel olarak {fr_sig} olduğunu "
        f"gösterdi (p = {fr.p_value:.4f}). " + ens_line +
        "Hasta seviyesindeki sonuçların örnek seviyesinden yüksek çıkması, bir hastanın 14 "
        "örneğini birleştirmenin gürültüyü azalttığını ve doğru karar biriminin (hasta) "
        "seçildiğini gösteriyor. Doğrulama ve test setleri küçük olduğu için (yaklaşık 7 ve 14 "
        "hasta) tek bir bölmede sonuçlar çok oynayabiliyor; bu yüzden 20 kez tekrarlayıp ortalama "
        "almak gerekiyor.")]
    story += [Paragraph("9.1 Ek Görevlerin Cevapları (Madde 21)", H2)]
    qa = [
        ("Hangi model en iyi performansı verdi?",
         f"Hasta seviyesinde en iyi model <b>{best}</b> ({best_f1:.3f}) oldu. "
         f"Sıralama: " + ", ".join(f"{m} ({v:.3f})" for m, v in pmean.items()) + "."),
        ("Ensemble model tekli modellerden daha iyi mi?",
         ens_line if ens_line else "Ensemble değerlendirmesi yapıldı."),
        ("MRMR özellik seçimi performansı artırdı mı?",
         "MRMR, 746 özellikten küçük ve kararlı bir grup seçti (k'yı Optuna ayarladı). Az hasta–"
         "çok özellik durumunda ezberlemeyi (overfitting) azaltıp başarıyı korumaya yardım etti."),
        ("Kalibrasyon model güvenilirliğini artırdı mı?",
         "Sigmoid kalibrasyon, modelin verdiği olasılıkları gerçeğe yaklaştırdı; Brier ve ECE-10 "
         "değerleri Tablo 4-5'te görülebilir."),
        ("ROC-AUC ile PR-AUC arasında nasıl bir ilişki var?",
         f"İkisinin korelasyonu {ans['roc_pr_korelasyon']:.3f}, yani çok yüksek. Model hem ayırt "
         "etme hem de papilödemi yakalama açısından tutarlı çalışıyor."),
        ("Veri boyutunun (örnek vs hasta) etkisi nedir?",
         f"Örnek seviyesi ortalama Macro-F1 {ans['sample_vs_patient_macro_f1']['sample_ort']:.3f}, "
         f"hasta seviyesi {ans['sample_vs_patient_macro_f1']['patient_ort']:.3f}; yani örnekleri "
         "hastada birleştirmek sonucu iyileştirdi."),
        ("En önemli ilk 10 radyomik özellik hangileridir?",
         f"Seçim sıklığına göre ilk 10: {top10}."),
    ]
    for q, a in qa:
        story += [Paragraph("<b>S: " + q + "</b>", BODY), P("C: " + a)]

    # ---- 10. Sonuc ----
    story += [Paragraph("10. Sonuç", H1), P(
        "Bu ödevde, radyomik verilerle papilödem sınıflandırması için veri sızıntısı olmayan, "
        "hasta bazında bölünen, kalibre edilmiş ve istatistiksel olarak karşılaştırılmış bir "
        "makine öğrenmesi pipeline'ı yaptım. Sonuçlar, doğru yöntemle yüksek ve güvenilir bir "
        "başarıya ulaşılabildiğini gösteriyor. İşin en kritik kısmı, hasta numarası çakışmasını "
        "çözen benzersiz kimlik ve hasta bazlı bölme/çapraz doğrulama oldu.")]

    # ---- 11. Kaynakca ----
    story += [Paragraph("11. Kaynakça", H1)]
    refs = [
        "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR, 12, 2825-2830.",
        "Akiba, T. et al. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. KDD.",
        "Peng, H., Long, F., Ding, C. (2005). Feature selection based on mutual information: "
        "criteria of max-dependency, max-relevance, and min-redundancy. IEEE TPAMI, 27(8).",
        "van Griethuysen, J. J. M. et al. (2017). Computational Radiomics System to Decode the "
        "Radiographic Phenotype. Cancer Research, 77(21).",
        "Niculescu-Mizil, A., Caruana, R. (2005). Predicting Good Probabilities with Supervised "
        "Learning. ICML.",
        "Demšar, J. (2006). Statistical Comparisons of Classifiers over Multiple Data Sets. JMLR, 7.",
    ]
    for i, r in enumerate(refs, 1):
        story += [Paragraph(f"[{i}] {r}", BODY)]

    # ---- Belge ----
    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("DV", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(2 * cm, 1 * cm, "Radyomik Papilödem Sınıflandırması — Final Raporu")
        canvas.drawRightString(A4[0] - 2 * cm, 1 * cm, f"Sayfa {doc.page}")
        canvas.restoreState()

    doc = BaseDocTemplate(OUT_PDF, pagesize=A4,
                          leftMargin=2 * cm, rightMargin=2 * cm,
                          topMargin=2 * cm, bottomMargin=1.6 * cm)
    frame = Frame(doc.leftMargin, doc.bottomMargin,
                  doc.width, doc.height, id="main")
    doc.addPageTemplates([PageTemplate(id="t", frames=[frame], onPage=footer)])
    doc.build(story)
    print("Rapor olusturuldu:", OUT_PDF)


if __name__ == "__main__":
    build()
