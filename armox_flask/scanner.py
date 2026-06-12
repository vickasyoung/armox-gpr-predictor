# scanner.py — range scan over temper temp × time

import io
import csv
import numpy as np
from model import predict


def _validate(t_step, tm_step, t_lo, t_hi, tm_lo, tm_hi):
    if t_step <= 0 or tm_step <= 0:
        raise ValueError("Step sizes must be positive")
    if t_lo > t_hi or tm_lo > tm_hi:
        raise ValueError("Lower bound exceeds upper bound")
    n_points = ((t_hi - t_lo) / t_step + 1) * ((tm_hi - tm_lo) / tm_step + 1)
    if n_points > 10_000:
        raise ValueError(f"Scan too large ({int(n_points)} points) — reduce range or increase step")


def run_scan_rows(anneal_c: float,
                  t_lo: float, t_hi: float, t_step: float,
                  tm_lo: float, tm_hi: float, tm_step: float) -> list:
    """
    Core scan logic — returns a list of dicts.
    Used by /scan_json (browser table) and run_scan (CSV export).
    Separated so both endpoints share one source of truth.
    """
    _validate(t_step, tm_step, t_lo, t_hi, tm_lo, tm_hi)

    rows = []
    temper_vals = np.arange(t_lo,  t_hi  + t_step  * 0.5, t_step)
    time_vals   = np.arange(tm_lo, tm_hi + tm_step * 0.5, tm_step)

    for t in temper_vals:
        for tm in time_vals:
            result = predict(anneal_c, float(t), float(tm))
            rows.append({
    "anneal_c":    anneal_c,
    "temper_c":    round(float(t),  1),
    "time_min":    round(float(tm), 1),
    "hjp":         result["hjp"],
    "nucleation":  "Bulk" if result["bulk"] else "Dislocation",
    "ys":          result["ys"],
    "ys_std":      result["ys_std"],
    "ys_lo":       result["ys_lo"],
    "ys_hi":       result["ys_hi"],
    "ys_cert":     result["ys_cert"],
    "hb":          result["hb"],
    "hb_std":      result["hb_std"],
    "hb_lo":       result["hb_lo"],
    "hb_hi":       result["hb_hi"],
    "hb_cert":     result["hb_cert"],
    "in_spec":     result["in_spec"],
    "ce_r":        result["ce_r"],
    "ce_cert":     result["ce_cert"],
    "ep_r":        result["ep_r"],
    "ep_cert":     result["ep_cert"],
})

    return rows


def run_scan(anneal_c: float,
             t_lo: float, t_hi: float, t_step: float,
             tm_lo: float, tm_hi: float, tm_step: float) -> str:
    """
    CSV wrapper around run_scan_rows.
    Returns a CSV string ready to stream as a download.
    """
    rows = run_scan_rows(anneal_c, t_lo, t_hi, t_step, tm_lo, tm_hi, tm_step)

    if not rows:
        return ""

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()