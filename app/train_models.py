"""Entraîne et enregistre les modèles déployés dans l'application Flask.

Nous déployons Extra Trees, la variante la mieux classée dans nos résultats (rang moyen 4,6),
statistiquement à égalité avec le Multi-Level Stacking mais beaucoup plus simple, plus rapide
et explicable avec SHAP.

Usage :
    python train_models.py              # entraîne les 4 modèles
    python train_models.py D1 D9        # entraîne seulement D1 et D9

Chaque modèle est enregistré dans models/<dataset>.joblib.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from data_utils import DATASETS, load_dataset

warnings.filterwarnings("ignore")
SEED = 42
MODELS_DIR = Path(__file__).resolve().parent / "models"

# Les 4 maladies déployées. Nous retenons des datasets binaires dont la classe positive
# est bien la maladie, avec des variables qu'un médecin peut renseigner.
DEPLOY = {
    "D1": dict(title="Maladie cardiaque", positive="Maladie cardiaque", negative="Pas de maladie cardiaque"),
    "D4": dict(title="Insuffisance cardiaque : risque de décès", positive="Risque de décès élevé",
               negative="Risque de décès faible",
               # 'time' est la durée du suivi : elle n'est pas connue au moment de la prédiction
               drop=["time"]),
    "D9": dict(title="Diabète", positive="Diabète", negative="Pas de diabète",
               # dans Pima, la valeur 0 signifie « mesure absente » pour ces variables
               zeros_as_missing=["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]),
    "D13": dict(title="Maladie rénale chronique", positive="Maladie rénale chronique",
                negative="Pas de maladie rénale chronique"),
}

# Libellés lisibles pour le formulaire (clé = nom de colonne en minuscules).
LABELS = {
    # D1
    "age": "Âge (années)", "sex": "Sexe (1 = homme, 0 = femme)",
    "chest pain type": "Type de douleur thoracique (1 à 4)", "resting bp s": "Tension au repos (mm Hg)",
    "cholesterol": "Cholestérol (mg/dl)", "fasting blood sugar": "Glycémie à jeun > 120 mg/dl (1 = oui)",
    "resting ecg": "ECG au repos (0 à 2)", "max heart rate": "Fréquence cardiaque maximale",
    "exercise angina": "Angine à l'effort (1 = oui)", "oldpeak": "Dépression du segment ST (oldpeak)",
    "st slope": "Pente du segment ST (1 à 3)",
    # D4
    "anaemia": "Anémie (1 = oui)", "creatinine_phosphokinase": "Créatine phosphokinase (mcg/l)",
    "diabetes": "Diabète (1 = oui)", "ejection_fraction": "Fraction d'éjection (%)",
    "high_blood_pressure": "Hypertension (1 = oui)", "platelets": "Plaquettes (kiloplaquettes/ml)",
    "serum_creatinine": "Créatinine sérique (mg/dl)", "serum_sodium": "Sodium sérique (mEq/l)",
    "smoking": "Fumeur (1 = oui)",
    # D9
    "pregnancies": "Nombre de grossesses", "glucose": "Glycémie (mg/dl)",
    "bloodpressure": "Tension diastolique (mm Hg)", "skinthickness": "Pli cutané du triceps (mm)",
    "insulin": "Insuline (µU/ml)", "bmi": "IMC (kg/m²)",
    "diabetespedigreefunction": "Antécédents familiaux (score DPF)",
    # D13
    "bp": "Tension (mm Hg)", "sg": "Densité urinaire", "al": "Albumine urinaire (0 à 5)",
    "su": "Sucre urinaire (0 à 5)", "rbc": "Globules rouges urinaires", "bu": "Urée sanguine (mg/dl)",
    "sc": "Créatinine sérique (mg/dl)", "sod": "Sodium (mEq/l)", "pot": "Potassium (mEq/l)",
    "hemo": "Hémoglobine (g/dl)", "wbcc": "Globules blancs (/mm³)", "rbcc": "Globules rouges (millions/mm³)",
    "htn": "Hypertension (1 = oui)",
}

GRID = {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 10], "clf__max_features": ["sqrt", 0.5]}


def make_pipeline(X, y):
    """Même préparation que dans le notebook : imputation, min-max, one-hot, puis SMOTE."""
    num = X.select_dtypes(include=np.number).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", MinMaxScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ], remainder="drop")
    k = int(max(1, min(5, np.bincount(y).min() - 1)))
    return ImbPipeline([("prep", prep), ("smote", SMOTE(k_neighbors=k, random_state=SEED)),
                        ("clf", ExtraTreesClassifier(random_state=SEED, n_jobs=-1))])


def describe_features(X):
    """Décrit chaque variable pour construire le formulaire de l'application."""
    feats = []
    for c in X.columns:
        s = X[c]
        f = {"name": c, "label": LABELS.get(c.lower(), c)}
        if pd.api.types.is_numeric_dtype(s):
            vals = s.dropna()
            uniq = np.sort(vals.unique())
            is_int = bool(np.all(np.mod(vals, 1) == 0))
            if is_int and len(uniq) <= 6:            # variable codée (0/1, 1 à 4…) -> liste déroulante
                f.update(kind="choice", options=[int(u) for u in uniq], default=int(vals.mode().iloc[0]))
            else:
                f.update(kind="number", min=float(vals.min()), max=float(vals.max()),
                         default=float(round(vals.median(), 2)), step=1 if is_int else "any")
        else:
            opts = sorted(s.dropna().astype(str).unique().tolist())
            f.update(kind="choice", options=opts, default=str(s.mode().iloc[0]))
        feats.append(f)
    return feats


def train_one(did):
    spec, cfg = DATASETS[did], DEPLOY[did]
    d = load_dataset(did, spec)
    if d is None:
        raise RuntimeError(f"{did} introuvable : placez le CSV dans data/{did}/ ou vérifiez la connexion.")
    X, y = d["X"].copy(), d["y"]
    X = X.drop(columns=[c for c in cfg.get("drop", []) if c in X.columns])
    for c in cfg.get("zeros_as_missing", []):
        if c in X.columns:
            X[c] = X[c].replace(0, np.nan)

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    search = GridSearchCV(make_pipeline(X, y), GRID, cv=cv, scoring="f1", n_jobs=-1).fit(X, y)
    best = search.best_estimator_

    # Performances honnêtes : prédictions en validation croisée, jamais sur des patients vus.
    proba = cross_val_predict(best, X, y, cv=cv, method="predict_proba")[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
               "recall": recall_score(y, pred), "f1": f1_score(y, pred), "auc": roc_auc_score(y, proba)}

    best.fit(X, y)   # modèle final, entraîné sur tous les patients
    bundle = dict(dataset=did, name=spec["name"], **cfg, model=best, features=describe_features(X),
                  columns=list(X.columns), metrics={k: round(float(v), 4) for k, v in metrics.items()},
                  best_params={k.replace("clf__", ""): v for k, v in search.best_params_.items()},
                  n_patients=int(len(y)), n_positive=int(y.sum()), classes=[str(c) for c in d["classes"]])
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, MODELS_DIR / f"{did}.joblib")
    return bundle


if __name__ == "__main__":
    todo = sys.argv[1:] or list(DEPLOY)
    for did in todo:
        t0 = time.time()
        b = train_one(did)
        m = b["metrics"]
        print(f"{did} ({b['title']}) : {b['n_patients']} patients | accuracy {m['accuracy']:.3f} | "
              f"recall {m['recall']:.3f} | F1 {m['f1']:.3f} | AUC {m['auc']:.3f} | "
              f"{json.dumps(b['best_params'], default=str)} | {time.time() - t0:.0f} s")
    print(f"Modèles enregistrés dans {MODELS_DIR}")
