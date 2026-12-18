"""Configuración central, rutas y taxonomía de variables del proyecto."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TARGET = "monthly_rent_rub"
LOG_TARGET = "log_rent"
SEED = 42

# Taxonomía analítica de variables
CONTINUOUS_COLS = [
    "lat",
    "lon",
    "total_area",
    "to_center_km",
    "metro_distance_min",
    "monthly_rent_rub",
]
DISCRETE_COLS = ["floor", "total_floors", "building_year"]
ORDINAL_COLS = ["rooms", "renovation", "deposit_months"]
NOMINAL_COLS = ["district", "okrug", "building_type", "metro_station", "metro_line"]
BOOL_COLS = ["furnished", "pets_allowed"]
TEMPORAL_COLS = ["date_posted"]
ID_COLS = ["id"]
LEAKAGE_COLS = ["rent_per_sqm"]

RENOVATION_ORDER = ["no_renovation", "cosmetic", "euro", "designer"]

OKRUG_MACRO_MAP = {
    "CAO": "Centro (CAO)",
    "SAO": "Anillo Tradicional",
    "SVAO": "Anillo Tradicional",
    "VAO": "Anillo Tradicional",
    "YuAO": "Anillo Tradicional",
    "YuZAO": "Anillo Tradicional",
    "ZAO": "Anillo Tradicional",
    "SZAO": "Anillo Tradicional",
    "NAO": "Nuevo Moscú (NAO/TAO)",
    "TAO": "Nuevo Moscú (NAO/TAO)",
    "ZelAO": "Exclave (ZelAO)",
}
