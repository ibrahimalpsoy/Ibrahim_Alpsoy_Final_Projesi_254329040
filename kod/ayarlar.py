"""
Global yapilandirma ve sabitler.

Tum pipeline boyunca tek bir kaynaktan beslenen ayar dosyasi. Hizli "smoke test"
ile tam calistirma arasinda gecis yapmak icin SMOKE_TEST anahtari kullanilir.
"""
from __future__ import annotations
import os

# ----------------------------------------------------------------------------
# Yollar
# ----------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NORMAL_CSV = os.path.join(PROJECT_ROOT, "normal_radiomics.csv")
PAPIL_CSV = os.path.join(PROJECT_ROOT, "papilodem_radiomics.csv")

RESULTS_DIR = os.path.join(PROJECT_ROOT, "ciktilar")
FIG_DIR = os.path.join(RESULTS_DIR, "grafikler")
TABLE_DIR = os.path.join(RESULTS_DIR, "tablolar")
ARTIFACT_DIR = os.path.join(RESULTS_DIR, "ham_sonuclar")
RAPOR_DIR = os.path.join(PROJECT_ROOT, "rapor")
NOTEBOOK_DIR = os.path.join(PROJECT_ROOT, "notebook")
for _d in (RESULTS_DIR, FIG_DIR, TABLE_DIR, ARTIFACT_DIR, RAPOR_DIR, NOTEBOOK_DIR):
    os.makedirs(_d, exist_ok=True)

# ----------------------------------------------------------------------------
# Veri sutunlari
# ----------------------------------------------------------------------------
PATIENT_COL = "PatientIndex"     # dosya icinde hasta numarasi (dosyalar arasi CAKISIR!)
SIDE_COL = "SideStandard"        # Left / Right  -> goz bilgisi (model ozelligi DEGIL)
LABEL_COL = "label"              # uretecegimiz hedef: Normal=0, Papilodem=1
GROUP_COL = "patient_uid"        # global benzersiz hasta kimligi (sizinti onleme icin sart)
META_COLS = [PATIENT_COL, SIDE_COL, LABEL_COL, GROUP_COL]

CLASS_NAMES = ["Normal", "Papilodem"]

# ----------------------------------------------------------------------------
# Onisleme esikleri (odev metni 5. bolum)
# ----------------------------------------------------------------------------
LOW_VARIANCE_THRESHOLD = 1e-8    # sabit/neredeyse sabit ozellikleri at
CORRELATION_THRESHOLD = 0.95     # Pearson |r| > 0.95 olan ciftlerden birini at

# ----------------------------------------------------------------------------
# Deney ayarlari
# ----------------------------------------------------------------------------
RANDOM_STATE = 42

SMOKE_TEST = os.environ.get("SMOKE_TEST", "0") == "1"

if SMOKE_TEST:
    # Kodun dogrulugunu hizlica test etmek icin kucuk ayar
    N_OUTER_SPLITS = 2
    N_TRIALS = 5
    INNER_FOLDS = 2
    MODELS_TO_RUN = ["LR", "RF"]
else:
    # workflow.png'ye sadik tam calistirma
    N_OUTER_SPLITS = 20          # "Outer loop: 20 repeated patient-level splits"
    N_TRIALS = 50                # "50 trials per model and split" (odev: en az 50)
    INNER_FOLDS = 3              # StratifiedGroupKFold ic capraz dogrulama
    MODELS_TO_RUN = ["LR", "SVM", "RF", "ET", "GB", "KNN"]

# Split oranlari (hasta seviyesinde): %70 train / %10 val / %20 test
TRAIN_FRAC = 0.70
VAL_FRAC = 0.10
TEST_FRAC = 0.20

# MRMR ile secilecek ozellik sayisi araligi (Optuna hiperparametresi)
MRMR_K_MIN = 5
MRMR_K_MAX = 40

# Threshold optimizasyonu (workflow: 0.05-0.95, step 0.01)
THRESHOLD_GRID_MIN = 0.05
THRESHOLD_GRID_MAX = 0.95
THRESHOLD_GRID_STEP = 0.01

# Kalibrasyon ECE bin sayisi (workflow: ECE-10)
ECE_N_BINS = 10

# Ensemble (workflow + odev: soft voting RF+ET+GB)
ENSEMBLE_MEMBERS = ["RF", "ET", "GB"]

# Feature stability secim frekansi esikleri (workflow: %50/60/70/80)
STABILITY_THRESHOLDS = [0.50, 0.60, 0.70, 0.80]

N_JOBS = -1
