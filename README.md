# Radyomik Verilerle Papilödem Sınıflandırması

Bu benim Yapay Zeka dersi final ödevim. Amacım, radyomik özellikleri kullanarak bir
örneğin **papilödem mi yoksa normal mi** olduğunu tahmin eden bir makine öğrenmesi
modeli yapmak. (Normal = 0, Papilödem = 1)

## Veri
Bana iki dosya verildi:
- `normal_radiomics.csv` → normal hastalar (48 hasta)
- `papilodem_radiomics.csv` → papilödem hastaları (21 hasta)

Her hastanın 14 örneği var (7 kesit × 2 göz) ve her örnekte 746 tane radyomik özellik
bulunuyor. Toplamda 966 örnek, 69 hasta.

**Dikkat ettiğim önemli bir nokta:** İki dosyada da hasta numaraları 1'den başlıyor,
yani aynı numaralar iki dosyada da var. Direkt birleştirsem "normal 5. hasta" ile
"papilödem 5. hasta" aynı kişi sanılırdı. Bu yüzden birleştirmeden önce herkese
benzersiz bir kimlik verdim (normaller `N_1`, papilödemler `P_1` gibi). Yoksa sonuçlar
yanlış (şişirilmiş) çıkardı.

## Ne yaptım (adım adım)
1. İki veriyi birleştirip etiketledim.
2. Hastaları %70 eğitim / %10 doğrulama / %20 test olarak böldüm. Aynı hasta iki gruba
   birden düşmesin diye bölmeyi **hasta bazında** yaptım (veri sızıntısı olmasın diye).
   Bunu farklı bölmelerle 20 kez tekrarladım.
3. Veriyi temizledim: eksikleri doldurma, gereksiz ve birbirine çok benzeyen özellikleri
   atma, ölçekleme.
4. **MRMR** yöntemiyle işe yarayan özellikleri seçtim (746 taneden küçük bir alt küme).
5. **Optuna** ile modellerin ayarlarını (hiperparametre) optimize ettim.
6. 6 model denedim: LR, SVM, RF, ET, GB, KNN. Bir de RF+ET+GB'yi birleştiren bir
   ensemble modeli kurdum.
7. Modellerin olasılık çıktılarını kalibre ettim.
8. Test setinde sonuçları ölçtüm, grafikleri çizdim ve istatistik testlerini yaptım.

> En önemli kural: test verisini sadece en sonda kullandım, model eğitim sırasında onu
> hiç görmedi.

## Sonuç (kısaca)
En iyi model **GB (Gradient Boosting)** çıktı. Hasta bazında Macro-F1 ≈ 0.86,
ROC-AUC ≈ 0.94. Detaylar raporda var.

## Nasıl çalıştırılır
Önce kütüphaneleri kur:
```bash
pip install -r requirements.txt
```
Sonra:
```bash
cd kod
python deney_calistir.py     # modeli eğitir (~1 saat sürer)
python ciktilari_uret.py     # grafikleri, tabloları, raporu ve notebook'u üretir
```
Not: Sonuçlar zaten `ciktilar/ham_sonuclar/` içinde kayıtlı. Yani deneyi tekrar
çalıştırmadan sadece `python ciktilari_uret.py` ile rapor/grafikler yeniden üretilebilir.
Modeli sıfırdan eğitmek istersen, verilen iki CSV dosyasını ana klasöre koyman gerekiyor.

## Klasörler ne işe yarıyor
- **kod/** → bütün Python kodlarım
- **ciktilar/** → üretilen her şey
  - `grafikler/` → grafikler (ROC, PR, confusion matrix vb.)
  - `tablolar/` → sonuç tabloları
  - `ham_sonuclar/` → deneyin ham çıktıları (rapor bunlardan üretiliyor)
- **rapor/** → PDF rapor
- **notebook/** → Jupyter notebook

## kod/ içindeki dosyalar
- `ayarlar.py` → bütün ayarlar tek yerde
- `veri_hazirlik.py` → veriyi yükleme + benzersiz hasta kimliği
- `onisleme.py` → veri temizleme + MRMR özellik seçimi
- `modeller.py` → 6 model ve Optuna ayar aralıkları
- `pipeline.py` → asıl işi yapan kısım (önişleme + MRMR + optimizasyon + kalibrasyon)
- `agregasyon.py` → 14 örneği tek hasta kararına çevirme + eşik seçimi
- `metrikler.py` → bütün metrikler (F1, AUC, Brier, ECE...)
- `deney_calistir.py` → ana deney (20 tekrarı çalıştırır)
- `kestirme_dogrula.py` → hızlandırmanın doğru çalıştığının kanıtı
- `kesifsel_analiz.py` → veri keşfi (EDA)
- `grafik_uret.py` → 6 zorunlu grafiği çizer
- `analiz.py` → istatistik testleri + sonuç tabloları
- `rapor_uret.py` → PDF raporu üretir
- `notebook_uret.py` → Jupyter notebook'u üretir
- `ciktilari_uret.py` → yukarıdakilerin hepsini sırayla çalıştırır

## Teslim ettiklerim
- Kodlar → `kod/`
- PDF rapor → `rapor/Final_Rapor_Radyomik_Papilodem.pdf`
- Jupyter notebook → `notebook/radyomik_papilodem_analizi.ipynb`
- Grafikler → `ciktilar/grafikler/`
- Sonuç tabloları → `ciktilar/tablolar/`
