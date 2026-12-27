"""Chargement et nettoyage des datasets.

Ces fonctions sont reprises telles quelles du notebook (section 3), pour que l'application
prépare les données exactement comme lors de nos expériences.
"""
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Dossier des données : par défaut le dossier data/ du projet (le même que le notebook).
DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
DROP_ID_COLUMNS = True
DROP_DUPLICATES = False

DATASETS = {
 "D1":  dict(name="Heart Disease (Comprehensive)", disease="Heart", source="kaggle",
             slug="sid321axn/heart-statlog-cleveland-hungary-final", file="heart_statlog_cleveland_hungary_final.csv",
             target="target", expected=(1190, 629, 561)),
 "D2":  dict(name="Heart attack possibility", disease="Heart", source="kaggle",
             slug="nareshbhat/health-care-data-set-on-heart-attack-possibility", file="heart.csv",
             target="target", expected=(303, 165, 138)),
 "D3":  dict(name="Heart Disease Dataset", disease="Heart", source="kaggle",
             slug="johnsmith88/heart-disease-dataset", file="heart.csv", target="target", expected=(1025, 526, 499)),
 "D4":  dict(name="Heart Failure Prediction", disease="Heart", source="kaggle",
             slug="andrewmvd/heart-failure-clinical-data", file="heart_failure_clinical_records_dataset.csv",
             target="DEATH_EVENT", expected=(299, 96, 203)),
 "D5":  dict(name="Liver Disorders (BUPA)", disease="Liver", source="uci", uci_id=60,
             target="selector", expected=(345, 200, 145)),
 "D6":  dict(name="Indian Liver Patient (ILPD)", disease="Liver", source="uci", uci_id=225,
             target=None, expected=(583, 167, 416)),
 "D7":  dict(name="COVID-19 effect on liver cancer", disease="Liver", source="kaggle",
             slug="fedesoriano/covid19-effect-on-liver-cancer-prediction-dataset", file=None,
             target=None, expected=(450, 310, 140)),
 "D8":  dict(name="Early-stage diabetes risk", disease="Diabetes", source="uci", uci_id=529,
             target="class", expected=(520, 320, 200)),
 "D9":  dict(name="Diabetes (Pima, KNN)", disease="Diabetes", source="kaggle",
             slug="abdallamahgoub/diabetes", file="diabetes.csv", target="Outcome", expected=(768, 268, 500)),
 "D10": dict(name="Diabetes Dataset 2019", disease="Diabetes", source="kaggle",
             slug="tigganeha4/diabetes-dataset-2019", file=None, target="Diabetic", expected=(952, 267, 685)),
 "D11": dict(name="Diabetic Retinopathy Debrecen", disease="Diabetes", source="uci", uci_id=329,
             target="Class", expected=(1151, 611, 540)),
 "D12": dict(name="Chronic Kidney Disease", disease="Kidney", source="kaggle",
             slug="mansoordaku/ckdisease", file="kidney_disease.csv", target="classification", expected=(400, 150, 250)),
 "D13": dict(name="Chronic Kidney Disease (13 attr.)", disease="Kidney", source="kaggle",
             slug="abhia1999/chronic-kidney-disease", file="new_model.csv", target="Class", expected=(400, 250, 150)),
 "D14": dict(name="Kidney Stone", disease="Kidney", source="kaggle",
             slug="harshghadiya/kidneystone", file=None, target=None, expected=(90, 45, 45)),
 "D15": dict(name="Skin Cancer HAM10000 (metadata)", disease="Skin", source="kaggle",
             slug="kmader/skin-cancer-mnist-ham10000", file="HAM10000_metadata.csv", single_file=True,
             target="dx", expected=(10015, None, None)),
 "D16": dict(name="Dermatology", disease="Skin", source="uci", uci_id=33,
             target="class", expected=(366, None, None)),
}

def _copy_into(src, dest):
    src = Path(src); dest.mkdir(parents=True, exist_ok=True)
    if src.is_dir(): shutil.copytree(src, dest, dirs_exist_ok=True)
    else: shutil.copy(src, dest / src.name)

def download_kaggle(spec, dest):
    errs = []
    try:
        import kagglehub
        if spec.get("single_file") and spec.get("file"):
            p = kagglehub.dataset_download(spec["slug"], path=spec["file"])
        else:
            p = kagglehub.dataset_download(spec["slug"])
        _copy_into(p, dest); return True
    except Exception as e:
        errs.append(f"kagglehub: {e}")
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate()
        if spec.get("single_file") and spec.get("file"):
            api.dataset_download_file(spec["slug"], spec["file"], path=str(dest))
            for z in dest.glob("*.zip"): shutil.unpack_archive(z, dest); z.unlink()
        else:
            api.dataset_download_files(spec["slug"], path=str(dest), unzip=True)
        return True
    except Exception as e:
        errs.append(f"kaggle api: {e}")
    print("   ! échec Kaggle :", " | ".join(errs)[:300]); return False

def download_uci(spec, dest):
    try:
        from ucimlrepo import fetch_ucirepo
        d = fetch_ucirepo(id=spec["uci_id"])
        df = d.data.original if getattr(d.data, "original", None) is not None \
             else pd.concat([d.data.features, d.data.targets], axis=1)
        dest.mkdir(parents=True, exist_ok=True); df.to_csv(dest / "data.csv", index=False); return True
    except Exception as e:
        print("   ! échec UCI :", str(e)[:300]); return False

def find_csv(folder, file=None):
    folder = Path(folder)
    if not folder.exists(): return None
    if file:
        hits = [p for p in folder.rglob("*") if p.name.lower() == file.lower()]
        if hits: return hits[0]
    files = [p for p in folder.rglob("*") if p.suffix.lower() in (".csv", ".data", ".txt", ".xlsx")]
    return max(files, key=lambda p: p.stat().st_size) if files else None

def read_any(path):
    if path.suffix.lower() == ".xlsx": return pd.read_excel(path)
    last = None
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):   # certains CSV Kaggle sont en Windows-1252
        try:
            return pd.read_csv(path, sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError as e:
            last = e
    raise last

NA_TOKENS = {"?", "", "nan", "NaN", "None", "none", "NA", "na", "null"}
def clean_frame(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed")]
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            s = df[c].astype(str).str.replace("\t", "", regex=False).str.strip()
            s = s.where(~s.isin(NA_TOKENS), np.nan)
            num = pd.to_numeric(s, errors="coerce")
            if s.notna().sum() > 0 and num.notna().sum() >= 0.9 * s.notna().sum():
                df[c] = num
            else:
                df[c] = s.str.lower()
    return df.dropna(axis=1, how="all")

def is_id_col(c):
    c = c.lower()
    return c in {"id", "patient_id", "patientid", "lesion_id", "image_id", "record_id"} or c.endswith("_id")

def pick_target(df, spec):
    tgt = spec.get("target")
    cols_lower = {c.lower(): c for c in df.columns}
    if tgt and tgt.lower() in cols_lower:
        return cols_lower[tgt.lower()]
    n, pos, neg = spec["expected"]
    if pos is not None:   # recherche d'une colonne binaire dont les effectifs collent au Tableau 2
        for c in df.columns:
            vc = df[c].value_counts()
            if len(vc) == 2 and sorted(vc.values.tolist()) == sorted([pos, neg]):
                return c
    if tgt:
        print(f"   ! cible '{tgt}' introuvable, dernière colonne utilisée")
    return df.columns[-1]

def load_dataset(did, spec, verbose=True):
    folder = DATA_DIR / did
    path = find_csv(folder, spec.get("file"))
    if path is None:
        if verbose: print(f"{did}: téléchargement ({spec['source']}) ...")
        ok = download_kaggle(spec, folder) if spec["source"] == "kaggle" else download_uci(spec, folder)
        path = find_csv(folder, spec.get("file")) if ok else None
    if path is None:
        print(f"{did}: INDISPONIBLE -> CSV à placer dans {folder}/"); return None
    df = clean_frame(read_any(path))
    if did == "D5" and "selector" not in [c.lower() for c in df.columns] and "drinks" in df.columns:
        print("   ! D5 : colonne 'selector' absente -> cible = drinks >= 3 (convention de Turney)")
        df["selector"] = (df["drinks"] >= 3).astype(int) + 1
        df = df.drop(columns=["drinks"])
    tcol = pick_target(df, spec)
    df = df.dropna(subset=[tcol])
    if DROP_DUPLICATES: df = df.drop_duplicates()
    y_raw = df[tcol]
    X = df.drop(columns=[tcol])
    if DROP_ID_COLUMNS:
        X = X.drop(columns=[c for c in X.columns if is_id_col(c)])
    if not pd.api.types.is_numeric_dtype(y_raw): y_raw = y_raw.astype(str)
    le = LabelEncoder().fit(y_raw)
    y = le.transform(y_raw)
    return dict(X=X.reset_index(drop=True), y=y, classes=list(le.classes_), target=tcol, path=str(path))
