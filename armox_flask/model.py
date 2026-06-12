# model.py — load joblib + all prediction logic

import numpy as np
import joblib
from config import (MODEL_PATH, HJP_C, HB_FACTOR,
                    TARGET_HB_LOW, TARGET_HB_HIGH,
                    TEMPER_MIN, TEMPER_MAX,
                    TIME_MIN,   TIME_MAX,
                    ANNEAL_MIN, ANNEAL_MAX)

# ══════════════════════════════════════════════════════════════════
#  SECTION 1 — Pure utilities
# ══════════════════════════════════════════════════════════════════

def compute_hjp(temper_c: float, time_min: float) -> float:
    """Hollomon-Jaffe Parameter: (T+273.15) * (C + log10(t))"""
    return (temper_c + 273.15) * (HJP_C + np.log10(max(time_min, 1e-5)))


BULK_ANNEAL_CENTRE = 850.0
BULK_ANNEAL_TOL    = 25.0

def nucleation_bulk(anneal_c: float, temper_c: float) -> int:
    """1 = bulk nucleation (850C anomaly), 0 = dislocation."""
    return 1 if (abs(anneal_c - BULK_ANNEAL_CENTRE) <= BULK_ANNEAL_TOL
                 and temper_c <= 140) else 0


def confidence_label(cert: float) -> str:
    """
    Confidence tier on the normalised 0-100% scale.
    Thresholds tuned for a 15-point dataset:
      >=85%  High   — near a training point
      >=55%  Medium — interpolating between points
      <55%   Low    — sparse region, prime AL acquisition target
    """
    if cert >= 85: return "High"
    if cert >= 55: return "Medium"
    return "Low"


def _to_cert(std: float, std_min: float, std_max: float) -> float:
    """
    Map GPR posterior std onto 0-100% certainty.
    std_min (near training points) -> 100%
    std_max (far from all data)    ->   0%
    Normalises against the model's own range so units don't matter.
    """
    span = std_max - std_min
    if span < 1e-9:
        return 50.0
    cert = 100.0 * (1.0 - (std - std_min) / span)
    return round(max(0.0, min(100.0, cert)), 1)


# ══════════════════════════════════════════════════════════════════
#  SECTION 2 — Calibration helpers
# ══════════════════════════════════════════════════════════════════

def _make_design_space_grid(n_temper: int = 40, n_time: int = 20):
    """
    Dense grid WITHIN actual design space bounds.

    BUG FIXED: Previous code probed HJP 6000-12000 hardcoded.
    Real design space (120-200C, 30-600 min) maps to HJP ~5300-6500.
    Probing outside inflated _YS_STD_MAX -> every real prediction
    looked ~99% certain by comparison.
    Now uses config bounds so calibration matches what users query.
    """
    tempers = np.linspace(TEMPER_MIN, TEMPER_MAX, n_temper)
    times   = np.linspace(TIME_MIN,   TIME_MAX,   n_time)
    tt, tm  = np.meshgrid(tempers, times)
    temper_flat = tt.ravel()
    time_flat   = tm.ravel()
    hjp_flat    = np.array([compute_hjp(t, tm_)
                             for t, tm_ in zip(temper_flat, time_flat)])
    return temper_flat, time_flat, hjp_flat


def _calibrate_2d(gpr, scaler):
    """Probe 2-feature GPR (HJP, bulk_flag) within real design space."""
    temper_flat, _, hjp_flat = _make_design_space_grid()
    bulk_flat = np.array([nucleation_bulk(900.0, t) for t in temper_flat])
    X_probe   = scaler.transform(np.column_stack([hjp_flat, bulk_flat]))
    _, stds   = gpr.predict(X_probe, return_std=True)
    return float(stds.min()), float(stds.max())


def _calibrate_1d(gpr, scaler):
    """Probe 1-feature GPR (HJP only) within real design space."""
    _, _, hjp_flat = _make_design_space_grid()
    X_probe = scaler.transform(hjp_flat.reshape(-1, 1))
    _, stds = gpr.predict(X_probe, return_std=True)
    return float(stds.min()), float(stds.max())


# ══════════════════════════════════════════════════════════════════
#  SECTION 3 — Model load
# ══════════════════════════════════════════════════════════════════

_bundle = {}

try:
    _bundle      = joblib.load(MODEL_PATH)
    gpr_ys       = _bundle["gpr_ys"]
    gpr_r_ce     = _bundle["gpr_r_ce"]
    gpr_r_ep     = _bundle["gpr_r_ep"]
    scaler_ce    = _bundle["scaler_ce"]
    scaler_r_ce  = _bundle["scaler_r_ce"]
    scaler_r_ep  = _bundle["scaler_r_ep"]
    AL_LOG       = _bundle.get("al_log", [])
    GA_OPT       = _bundle.get("ga_optimal", {})
    CV_STATS     = {
        "r2_ys":   _bundle.get("cv_r2_ys"),
        "rmse_ys": _bundle.get("cv_rmse_ys"),
        "r2_r_ce": _bundle.get("cv_r2_r_ce"),
        "r2_r_ep": _bundle.get("cv_r2_r_ep"),
    }
    MODEL_LOADED = True

    _YS_STD_MIN, _YS_STD_MAX = _calibrate_2d(gpr_ys,   scaler_ce)
    _CE_STD_MIN, _CE_STD_MAX = _calibrate_1d(gpr_r_ce, scaler_r_ce)
    _EP_STD_MIN, _EP_STD_MAX = _calibrate_1d(gpr_r_ep, scaler_r_ep)

    print("✅  gpr_armox_v3.joblib loaded successfully.")
    print(f"   HJP design range : {compute_hjp(TEMPER_MIN, TIME_MIN):.1f}"
          f" -> {compute_hjp(TEMPER_MAX, TIME_MAX):.1f}")
    print(f"   YS  std range    : {_YS_STD_MIN:.3f} -> {_YS_STD_MAX:.3f} MPa")
    print(f"   r_ce std range   : {_CE_STD_MIN:.4f} -> {_CE_STD_MAX:.4f} nm")
    print(f"   r_ep std range   : {_EP_STD_MIN:.4f} -> {_EP_STD_MAX:.4f} nm")
    print(f"   AL points so far : {len(AL_LOG)}")

except FileNotFoundError:
    gpr_ys = gpr_r_ce = gpr_r_ep = None
    scaler_ce = scaler_r_ce = scaler_r_ep = None
    AL_LOG, GA_OPT, CV_STATS = [], {}, {}
    MODEL_LOADED = False
    _YS_STD_MIN = _YS_STD_MAX = 0.0
    _CE_STD_MIN = _CE_STD_MAX = 0.0
    _EP_STD_MIN = _EP_STD_MAX = 0.0
    print("⚠️   gpr_armox_v3.joblib not found — place it next to app.py")

except (KeyError, Exception) as e:
    print(f"❌  Model file found but failed to load: {e}")
    raise


# ══════════════════════════════════════════════════════════════════
#  SECTION 4 — Predict
# ══════════════════════════════════════════════════════════════════

def predict(anneal_c: float, temper_c: float, time_min: float) -> dict:
    """Run all three GPR models and return full result dict."""
    if not MODEL_LOADED:
        raise RuntimeError(
            "Model not loaded — gpr_armox_v3.joblib not found next to app.py")

    HJP  = compute_hjp(temper_c, time_min)
    bulk = nucleation_bulk(anneal_c, temper_c)

    Xys         = scaler_ce.transform([[HJP, bulk]])
    ys_mu, ys_s = gpr_ys.predict(Xys, return_std=True)
    ys_mu       = float(ys_mu[0]);  ys_s = float(ys_s[0])

    Xce         = scaler_r_ce.transform([[HJP]])
    ce_mu, ce_s = gpr_r_ce.predict(Xce, return_std=True)
    ce_mu       = float(ce_mu[0]);  ce_s = float(ce_s[0])

    Xep         = scaler_r_ep.transform([[HJP]])
    ep_mu, ep_s = gpr_r_ep.predict(Xep, return_std=True)
    ep_mu       = float(ep_mu[0]);  ep_s = float(ep_s[0])

    hb      = ys_mu / HB_FACTOR
    in_spec = TARGET_HB_LOW <= hb <= TARGET_HB_HIGH

    ys_cert = _to_cert(ys_s, _YS_STD_MIN, _YS_STD_MAX)
    hb_cert = ys_cert
    ce_cert = _to_cert(ce_s, _CE_STD_MIN, _CE_STD_MAX)
    ep_cert = _to_cert(ep_s, _EP_STD_MIN, _EP_STD_MAX)

    return {
        "hjp":     round(HJP, 1),
        "bulk":    bulk,
        "ys":      round(ys_mu, 1),
        "ys_std":  round(ys_s, 2),
        "ys_lo":   round(ys_mu - 1.96 * ys_s, 1),
        "ys_hi":   round(ys_mu + 1.96 * ys_s, 1),
        "ys_cert": ys_cert,
        "ys_conf": confidence_label(ys_cert),
        "hb":      round(hb, 1),
        "hb_std":  round(ys_s / HB_FACTOR, 2),
        "hb_lo":   round((ys_mu - 1.96 * ys_s) / HB_FACTOR, 1),
        "hb_hi":   round((ys_mu + 1.96 * ys_s) / HB_FACTOR, 1),
        "hb_cert": hb_cert,
        "hb_conf": confidence_label(hb_cert),
        "in_spec": in_spec,
        "ce_r":    round(ce_mu, 3),
        "ce_std":  round(ce_s, 4),
        "ce_cert": ce_cert,
        "ep_r":    round(ep_mu, 3),
        "ep_std":  round(ep_s, 4),
        "ep_cert": ep_cert,
    }


# ══════════════════════════════════════════════════════════════════
#  SECTION 5 — Active Learning: suggest next experiment
# ══════════════════════════════════════════════════════════════════

def suggest_next_experiment(anneal_c: float = 900.0) -> dict:
    """
    Acquisition function: maximum variance.

    Scans the full design space and returns the point with the
    highest GPR posterior std — the most informative experiment
    to run next. This is what makes AL functional rather than
    cosmetic: the model tells you exactly where its uncertainty
    is highest so you target that experiment first.
    """
    if not MODEL_LOADED:
        raise RuntimeError("Model not loaded")

    temper_flat, time_flat, hjp_flat = _make_design_space_grid(
        n_temper=60, n_time=30)
    bulk_flat = np.array([nucleation_bulk(anneal_c, t) for t in temper_flat])
    X_cands   = scaler_ce.transform(np.column_stack([hjp_flat, bulk_flat]))
    _, stds   = gpr_ys.predict(X_cands, return_std=True)

    best_idx  = int(np.argmax(stds))
    cert_map  = [_to_cert(s, _YS_STD_MIN, _YS_STD_MAX) for s in stds]

    return {
        "temper_c":           round(float(temper_flat[best_idx]), 1),
        "time_min":           round(float(time_flat[best_idx]),   1),
        "hjp":                round(float(hjp_flat[best_idx]),    1),
        "uncertainty":        round(float(stds[best_idx]),        4),
        "cert_at_suggestion": round(float(cert_map[best_idx]),    1),
        "avg_cert_current":   round(float(np.mean(cert_map)),     1),
        "min_cert_current":   round(float(np.min(cert_map)),      1),
        "anneal_c":           anneal_c,
        "al_count":           len(AL_LOG),
    }


# ══════════════════════════════════════════════════════════════════
#  SECTION 6 — Active Learning: retrain with new point
# ══════════════════════════════════════════════════════════════════

def retrain_with_new_point(anneal_c: float, temper_c: float,
                            time_min: float, ys_measured: float) -> dict:
    """
    Add one new experimental result and refit gpr_ys in place.

    This closes the AL loop:
    - You run the experiment suggested by suggest_next_experiment()
    - Enter the measured YS here
    - GPR refits on N+1 points in <1 second
    - Uncertainty bars update across the whole design space
    - suggest_next_experiment() now returns a different point
    - Updated model saved to disk so it persists across restarts
    """
    global gpr_ys, AL_LOG
    global _YS_STD_MIN, _YS_STD_MAX

    if not MODEL_LOADED:
        raise RuntimeError("Model not loaded")

    HJP  = compute_hjp(temper_c, time_min)
    bulk = nucleation_bulk(anneal_c, temper_c)

    X_old        = gpr_ys.X_train_
    y_old        = gpr_ys.y_train_
    X_new_scaled = scaler_ce.transform([[HJP, bulk]])

    # GPR normalises y internally — match that normalisation
    y_mean       = float(gpr_ys._y_train_mean)
    y_std        = float(gpr_ys._y_train_std)
    y_new_norm   = np.array([(ys_measured - y_mean) / y_std])

    X_combined   = np.vstack([X_old, X_new_scaled])
    y_combined   = np.append(y_old, y_new_norm)
    gpr_ys.fit(X_combined, y_combined)

    # Recalibrate — model has changed
    _YS_STD_MIN, _YS_STD_MAX = _calibrate_2d(gpr_ys, scaler_ce)

    new_entry = {
        "iter":        len(AL_LOG) + 1,
        "temper":      round(temper_c, 1),
        "time":        round(time_min, 1),
        "bulk":        bulk,
        "sim_ys":      round(ys_measured, 1),
        "uncertainty": round(float(
            gpr_ys.predict(X_new_scaled, return_std=True)[1][0]), 4),
    }
    AL_LOG.append(new_entry)

    _bundle["gpr_ys"] = gpr_ys
    _bundle["al_log"] = AL_LOG
    joblib.dump(_bundle, MODEL_PATH)

    temper_flat, _, hjp_flat = _make_design_space_grid()
    bulk_flat    = np.array([nucleation_bulk(anneal_c, t) for t in temper_flat])
    X_probe      = scaler_ce.transform(np.column_stack([hjp_flat, bulk_flat]))
    _, stds_new  = gpr_ys.predict(X_probe, return_std=True)
    cert_map     = [_to_cert(s, _YS_STD_MIN, _YS_STD_MAX) for s in stds_new]

    return {
        "message":          f"Model retrained — now {len(AL_LOG)} AL points",
        "al_count":         len(AL_LOG),
        "new_entry":        new_entry,
        "ys_std_min":       round(_YS_STD_MIN, 4),
        "ys_std_max":       round(_YS_STD_MAX, 4),
        "avg_cert_updated": round(float(np.mean(cert_map)), 1),
        "min_cert_updated": round(float(np.min(cert_map)), 1),
    }