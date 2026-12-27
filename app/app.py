"""Application Flask : aide au diagnostic avec explication SHAP.

Lancement :
    python train_models.py   # une seule fois, pour créer les modèles
    python app.py            # puis ouvrir http://127.0.0.1:5000

L'application est un outil d'aide à la décision : elle ne remplace pas l'avis d'un médecin.
"""
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from flask import Flask, abort, jsonify, render_template, request

MODELS_DIR = Path(__file__).resolve().parent / "models"
app = Flask(__name__)
app.jinja_env.globals.update(cos_a=math.cos, sin_a=math.sin)
_cache = {}


def available_models():
    return sorted((p.stem for p in MODELS_DIR.glob("*.joblib")), key=lambda d: int(d[1:])) if MODELS_DIR.exists() else []


def get_model(did):
    """Charge un modèle (et son explicateur SHAP) une seule fois, puis le garde en mémoire."""
    if did not in _cache:
        path = MODELS_DIR / f"{did}.joblib"
        if not path.exists():
            abort(404)
        bundle = joblib.load(path)
        clf = bundle["model"].named_steps["clf"]
        bundle["explainer"] = shap.TreeExplainer(clf)
        _cache[did] = bundle
    return _cache[did]


def parse_input(bundle, source):
    """Construit la ligne patient à partir du formulaire ou du JSON, avec contrôle des valeurs."""
    row, errors = {}, []
    for f in bundle["features"]:
        raw = source.get(f["name"])
        if raw is None or str(raw).strip() == "":
            row[f["name"]] = np.nan            # valeur manquante : imputée par le pipeline
            continue
        if f["kind"] == "number" or (f["kind"] == "choice" and isinstance(f["options"][0], int)):
            try:
                row[f["name"]] = float(str(raw).replace(",", "."))
            except ValueError:
                errors.append(f"{f['label']} : nombre attendu")
        else:
            row[f["name"]] = str(raw)
    return pd.DataFrame([row], columns=bundle["columns"]), errors


def original_names(prep):
    """Associe chaque colonne transformée (après one-hot) à sa variable d'origine."""
    names = []
    for name, trans, cols in prep.transformers_:
        if name == "num":
            names += list(cols)
        elif name == "cat" and len(cols):
            for col, cats in zip(cols, trans.named_steps["oh"].categories_):
                names += [col] * len(cats)
    return names


def explain(bundle, X):
    """Contribution SHAP de chaque variable d'origine à la probabilité de la classe positive."""
    prep = bundle["model"].named_steps["prep"]
    Xt = prep.transform(X)
    sv = bundle["explainer"].shap_values(Xt, check_additivity=False)
    if isinstance(sv, list):               # anciennes versions de shap : une matrice par classe
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                       # versions récentes : (patients, variables, classes)
        sv = sv[:, :, 1]
    contrib = pd.Series(sv[0], index=original_names(prep)).groupby(level=0, sort=False).sum()
    base = np.atleast_1d(bundle["explainer"].expected_value)[-1]
    return contrib, float(base)


def tidy(v):
    """Affiche 4 au lieu de 4.0, et None pour une valeur manquante."""
    if isinstance(v, float):
        if np.isnan(v):
            return None
        return int(v) if v.is_integer() else v
    return v


def predict(bundle, X, threshold):
    proba = float(bundle["model"].predict_proba(X)[0, 1])
    contrib, base = explain(bundle, X)
    labels = {f["name"]: f["label"] for f in bundle["features"]}
    order = contrib.abs().sort_values(ascending=False).index
    return {
        "probability": proba,
        "threshold": threshold,
        "positive": proba >= threshold,
        "decision": bundle["positive"] if proba >= threshold else bundle["negative"],
        "base_probability": base,
        "contributions": [{"variable": v, "label": labels.get(v, v), "value": tidy(X.iloc[0][v]),
                           "contribution": float(contrib[v])} for v in order],
    }


@app.context_processor
def inject_nav():
    """Liste des modèles pour la barre latérale, sur toutes les pages."""
    return {"nav_models": [get_model(d) for d in available_models()]}


@app.route("/")
def index():
    models = [get_model(d) for d in available_models()]
    summary = {
        "n_models": len(models),
        "n_patients": sum(m["n_patients"] for m in models),
        "mean_auc": float(np.mean([m["metrics"]["auc"] for m in models])) if models else 0.0,
        "mean_recall": float(np.mean([m["metrics"]["recall"] for m in models])) if models else 0.0,
    }
    return render_template("index.html", models=models, summary=summary, active="home")


@app.route("/api")
def api_doc():
    return render_template("api.html", models=[get_model(d) for d in available_models()], active="api")


@app.route("/a-propos")
def about():
    return render_template("about.html", active="about")


@app.route("/predict/<did>", methods=["GET", "POST"])
def predict_page(did):
    bundle = get_model(did)
    values = {f["name"]: f["default"] for f in bundle["features"]}
    result, errors, threshold = None, [], 0.5
    if request.method == "POST":
        values = request.form.to_dict()
        threshold = float(values.pop("threshold", 0.5))
        X, errors = parse_input(bundle, values)
        if not errors:
            result = predict(bundle, X, threshold)
    max_abs = max((abs(c["contribution"]) for c in result["contributions"]), default=1) if result else 1
    return render_template("predict.html", m=bundle, values=values, result=result, errors=errors,
                           threshold=threshold, max_abs=max_abs or 1, active=did)


@app.route("/api/predict/<did>", methods=["POST"])
def api_predict(did):
    """API JSON : {"variable": valeur, ..., "threshold": 0.5} -> probabilité, décision et contributions."""
    bundle = get_model(did)
    data = request.get_json(force=True) or {}
    threshold = float(data.pop("threshold", 0.5))
    X, errors = parse_input(bundle, data)
    if errors:
        return jsonify({"errors": errors}), 400
    return jsonify(predict(bundle, X, threshold))


@app.route("/health")
def health():
    return jsonify({"status": "ok", "models": available_models()})


if __name__ == "__main__":
    if not available_models():
        print("Aucun modèle trouvé : lancez d'abord  python train_models.py")
    app.run(debug=False, port=5000)
