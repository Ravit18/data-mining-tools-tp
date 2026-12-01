"""Rutas, semilla y listas de columnas compartidas por notebooks y scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "bank_marketing.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
EXPERIMENTS_CSV = REPORTS_DIR / "tf1_experimentos.csv"
SELECTED_JSON = REPORTS_DIR / "tf1_config_seleccionada.json"
FINAL_MODEL = MODELS_DIR / "modelo_final.joblib"

UCI_ID = 222
SEED = 42
TARGET = "y"

# `duration` solo se conoce cuando la llamada ya terminó (y con ella el resultado),
# así que no puede usarse para decidir a quién llamar.
LEAKAGE_COLS = ["duration"]

# Proporciones del split estratificado train / validation / test
TEST_SIZE = 0.20
VAL_SIZE = 0.20

# Validación temporal (TF1), en posiciones de `orden`. El corte es el de la prueba temporal del TP1.
TEMPORAL_CUTOFF = 36163
# Inicio de feb, mar y may de 2009. Antes de la fila 24060 nadie tiene historial de campañas
# (`pdays`, `poutcome`), así que ventanas más tempranas entrenarían sin esa señal.
TEMPORAL_VAL_STARTS = [28905, 31201, 34177]
# Inicio de junio de 2009: divide la prueba final en dos tramos con tasas muy distintas.
JUNE_2009_START = 39752

NUM_SCALE = ["age", "day"]
NUM_SIGNED_LOG = ["balance"]
NUM_LOG = ["campaign", "previous", "pdays"]
NUM_FLAGS = ["contactado_antes"]
CAT_NOMINAL = ["job", "marital", "education", "contact", "month", "poutcome"]
CAT_BINARY = ["default", "housing", "loan"]

MONTH_ORDER = ["jan", "feb", "mar", "apr", "may", "jun",
               "jul", "aug", "sep", "oct", "nov", "dec"]
