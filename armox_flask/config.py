# config.py — all constants in one place

import os

# ── Model ──────────────────────────────────────────
MODEL_PATH     = os.path.join(os.path.dirname(__file__), "gpr_armox_v3.joblib")
HJP_C          = 20          # Hollomon-Jaffe constant
HB_FACTOR      = 2.645   # YS (MPa) → HB conversion

# ── Armox 600T target window ───────────────────────
TARGET_HB_LOW  = 550       # HB lower bound
TARGET_HB_HIGH = 650        # HB upper bound (slightly better than 640)

# ── Input bounds ───────────────────────────────────
ANNEAL_MIN, ANNEAL_MAX   = 750,  950
TEMPER_MIN, TEMPER_MAX   = 120,  200
TIME_MIN,   TIME_MAX     = 30,   600
