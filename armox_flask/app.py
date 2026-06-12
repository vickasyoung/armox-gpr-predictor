# app.py — Flask routes only
# Model logic      -> model.py
# Scan logic       -> scanner.py
# Experiment/AL    -> experiments.py
# Constants        -> config.py

from flask import Flask, render_template, request, jsonify, Response
import model as M
import scanner as S
from experiments import add_experiment, load_pending, safe_retrain
from config import (ANNEAL_MIN, ANNEAL_MAX,
                    TEMPER_MIN, TEMPER_MAX,
                    TIME_MIN,   TIME_MAX)

app = Flask(__name__)


# ── Pages ───────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html",
        model_loaded = M.MODEL_LOADED,
        cv           = M.CV_STATS,
        ga_opt       = M.GA_OPT,
        al_log       = M.AL_LOG,
    )


# ── Helpers ─────────────────────────────────────────────────────────

def _parse_scan_params(d):
    return (
        float(d.get("anneal_c", 900)),
        float(d["t_lo"]),  float(d["t_hi"]),  float(d["t_step"]),
        float(d["tm_lo"]), float(d["tm_hi"]), float(d["tm_step"]),
    )


# ── Predict ─────────────────────────────────────────────────────────

@app.route("/predict", methods=["POST"])
def predict():
    if not M.MODEL_LOADED:
        return jsonify({"error": "Model not loaded."}), 503
    d = request.get_json(force=True)
    try:
        anneal_c = float(d.get("anneal_c", 900))
        temper_c = float(d["temper_c"])
        time_min = float(d["time_min"])
    except (KeyError, ValueError) as e:
        return jsonify({"error": f"Invalid input: {e}"}), 400
    if not (TEMPER_MIN <= temper_c <= TEMPER_MAX):
        return jsonify({"error": f"Tempering temp must be {TEMPER_MIN}-{TEMPER_MAX} C"}), 400
    if not (TIME_MIN <= time_min <= TIME_MAX):
        return jsonify({"error": f"Time must be {TIME_MIN}-{TIME_MAX} min"}), 400
    try:
        return jsonify(M.predict(anneal_c, temper_c, time_min))
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ── Scan JSON ────────────────────────────────────────────────────────

@app.route("/scan_json", methods=["POST"])
def scan_json():
    if not M.MODEL_LOADED:
        return jsonify({"error": "Model not loaded."}), 503
    try:
        params = _parse_scan_params(request.get_json(force=True))
    except (KeyError, ValueError) as e:
        return jsonify({"error": f"Invalid scan params: {e}"}), 400
    try:
        rows = S.run_scan_rows(*params)
        return jsonify({"rows": rows})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ── Scan CSV ─────────────────────────────────────────────────────────

@app.route("/scan_csv", methods=["POST"])
def scan_csv():
    if not M.MODEL_LOADED:
        return jsonify({"error": "Model not loaded."}), 503
    try:
        params = _parse_scan_params(request.get_json(force=True))
    except (KeyError, ValueError) as e:
        return jsonify({"error": f"Invalid scan params: {e}"}), 400
    try:
        csv_data = S.run_scan(*params)
        return Response(csv_data, mimetype="text/csv",
                        headers={"Content-Disposition":
                                 "attachment; filename=armox_scan.csv"})
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ── AL Suggest ───────────────────────────────────────────────────────

@app.route("/suggest", methods=["GET"])
def suggest():
    if not M.MODEL_LOADED:
        return jsonify({"error": "Model not loaded."}), 503
    try:
        anneal_c = float(request.args.get("anneal_c", 900))
        return jsonify(M.suggest_next_experiment(anneal_c))
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ── Add Experiment (safe — no model touch) ───────────────────────────

@app.route("/add_experiment", methods=["POST"])
def add_experiment_route():
    """
    Saves one experiment to pending_experiments.json.
    Does NOT touch the model — zero crash risk.
    """
    d = request.get_json(force=True)
    try:
        anneal_c    = float(d.get("anneal_c", 900))
        temper_c    = float(d["temper_c"])
        time_min    = float(d["time_min"])
        ys_measured = float(d["ys_measured"])
    except (KeyError, ValueError) as e:
        return jsonify({"error": f"Invalid input: {e}"}), 400
    try:
        result = add_experiment(anneal_c, temper_c, time_min, ys_measured)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Get Pending Experiments ───────────────────────────────────────────

@app.route("/pending_experiments", methods=["GET"])
def pending_experiments_route():
    try:
        return jsonify({"experiments": load_pending()})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Safe Retrain (backed up + rollback on failure) ────────────────────

@app.route("/retrain_safe", methods=["POST"])
def retrain_safe():
    """
    Retrains GPR on ALL pending experiments at once.
    - Backs up model first
    - Builds fresh GPR (never mutates existing one)
    - Rolls back automatically on any failure
    - Clears pending list on success
    """
    try:
        result = safe_retrain()
        if not result.get("success"):
            return jsonify(result), 500
        return jsonify(result)
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ── Backward compat ───────────────────────────────────────────────────

@app.route("/scan", methods=["POST"])
def scan():
    return scan_csv()


# ── Run ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)