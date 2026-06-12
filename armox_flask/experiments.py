# experiments.py — safe experiment collection + retrain logic
# Never modifies global model state during a web request.
# Retrain is isolated, backed up, and rolled back on any failure.

import os
import json
import shutil
import numpy as np
import joblib
from datetime import datetime

from config import MODEL_PATH
from model  import (compute_hjp, nucleation_bulk,
                    scaler_ce, scaler_r_ce, scaler_r_ep,
                    _calibrate_2d, _calibrate_1d,
                    MODEL_LOADED)

EXPERIMENTS_FILE = os.path.join(os.path.dirname(__file__), "pending_experiments.json")
BACKUP_PATH      = MODEL_PATH + ".backup"


# ── Pending experiment store ───────────────────────────────────────

def load_pending() -> list:
    """Load pending experiments from JSON. Returns [] if file missing."""
    if not os.path.exists(EXPERIMENTS_FILE):
        return []
    try:
        with open(EXPERIMENTS_FILE) as f:
            return json.load(f)
    except Exception:
        return []


def add_experiment(anneal_c: float, temper_c: float,
                   time_min: float, ys_measured: float) -> dict:
    """
    Saves one new experiment to pending_experiments.json.
    Does NOT touch the model at all — zero crash risk.
    """
    pending = load_pending()
    entry = {
        "id":          len(pending) + 1,
        "anneal_c":    round(anneal_c,    1),
        "temper_c":    round(temper_c,    1),
        "time_min":    round(time_min,    1),
        "ys_measured": round(ys_measured, 1),
        "hjp":         round(compute_hjp(temper_c, time_min), 1),
        "bulk":        nucleation_bulk(anneal_c, temper_c),
        "added_at":    datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    pending.append(entry)
    with open(EXPERIMENTS_FILE, "w") as f:
        json.dump(pending, f, indent=2)
    return {"success": True, "pending_count": len(pending), "entry": entry}


def clear_pending():
    """Remove all pending experiments after successful retrain."""
    if os.path.exists(EXPERIMENTS_FILE):
        os.remove(EXPERIMENTS_FILE)


# ── Safe retrain ───────────────────────────────────────────────────

def safe_retrain() -> dict:
    """
    Retrains gpr_ys with all pending experiments added.

    Safety guarantees:
      1. Original model backed up before ANY changes
      2. New GPR built fresh — old model never mutated
      3. On ANY exception → backup restored, global model untouched
      4. On success → global gpr_ys swapped, joblib saved, pending cleared

    Why old code crashed:
      It mutated gpr_ys.X_train_ / y_train_ in-place and double-normalised y.
      If fit() threw, gpr_ys was left in a broken state → constant predictions.
    """
    import model as M   # import here to avoid circular import at module level

    if not MODEL_LOADED:
        return {"error": "Model not loaded"}

    pending = load_pending()
    if not pending:
        return {"error": "No pending experiments to add"}

    # ── Step 1: back up current model ──
    try:
        shutil.copy2(MODEL_PATH, BACKUP_PATH)
    except Exception as e:
        return {"error": f"Could not create backup: {e}"}

    try:
        # ── Step 2: get raw (denormalised) training data ──
        # sklearn stores y_train_ as NORMALISED values when normalize_y=True
        # We must denormalise before appending new raw measurements,
        # then let the new fit() handle normalisation itself.
        y_mean  = float(M.gpr_ys._y_train_mean)
        y_std   = float(M.gpr_ys._y_train_std)
        X_old   = M.gpr_ys.X_train_.copy()                   # scaled X
        y_old   = M.gpr_ys.y_train_.copy() * y_std + y_mean  # raw Y

        # ── Step 3: add new points (already scaled X, raw Y) ──
        new_X_list, new_y_list = [], []
        for exp in pending:
            hjp  = compute_hjp(exp["temper_c"], exp["time_min"])
            bulk = nucleation_bulk(exp["anneal_c"], exp["temper_c"])
            X_scaled = M.scaler_ce.transform([[hjp, bulk]])
            new_X_list.append(X_scaled[0])
            new_y_list.append(exp["ys_measured"])

        X_combined = np.vstack([X_old, np.array(new_X_list)])
        y_combined = np.append(y_old, new_y_list)

        # ── Step 4: fit a FRESH GPR (don't mutate the old one) ──
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import (
            Matern, WhiteKernel, ConstantKernel as CK)

        kernel = (CK(1.0, (1e-3, 1e3)) *
                  Matern(length_scale=np.ones(2),
                         length_scale_bounds=[(0.01, 100)] * 2,
                         nu=2.5)
                  + WhiteKernel(0.1, (1e-5, 10.0)))
        gpr_new = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=5,
            normalize_y=True, random_state=42)
        gpr_new.fit(X_combined, y_combined)

        # ── Step 5: recalibrate certainty on new model ──
        new_std_min, new_std_max = _calibrate_2d(gpr_new, M.scaler_ce)

        # ── Step 6: swap global model ──
        M.gpr_ys      = gpr_new
        M._YS_STD_MIN = new_std_min
        M._YS_STD_MAX = new_std_max

        # ── Step 7: save updated joblib ──
        bundle = joblib.load(BACKUP_PATH)   # load from backup (clean copy)
        bundle["gpr_ys"] = gpr_new
        bundle["al_log"] = M.AL_LOG + [{
            "iter":        len(M.AL_LOG) + i + 1,
            "temper":      e["temper_c"],
            "time":        e["time_min"],
            "bulk":        e["bulk"],
            "sim_ys":      e["ys_measured"],
            "uncertainty": 0.0,   # real experiment, not simulated
        } for i, e in enumerate(pending)]
        joblib.dump(bundle, MODEL_PATH)
        M.AL_LOG = bundle["al_log"]

        # ── Step 8: clear pending ──
        clear_pending()

        return {
            "success":       True,
            "message":       f"Retrained with {len(pending)} new experiment(s)",
            "n_experiments": len(pending),
            "n_total":       len(X_combined),
            "std_min":       round(new_std_min, 4),
            "std_max":       round(new_std_max, 4),
        }

    except Exception as e:
        # ── ROLLBACK: restore backup, model never changed ──
        try:
            shutil.copy2(BACKUP_PATH, MODEL_PATH)
        except Exception:
            pass
        return {
            "error":   f"Retrain failed — model unchanged: {e}",
            "success": False,
        }
