# Méthodes d'ensemble pour la prédiction de maladies : reproduction et amélioration

Projet de Machine Learning : reproduction critique de l'article de Mahajan et al. (2024),
*A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets*,
Health and Technology 14:597–613 ([DOI 10.1007/s12553-024-00835-w](https://doi.org/10.1007/s12553-024-00835-w)).

**Équipe :** [Nom 1], [Nom 2], [Nom 3], [Nom 4], [Nom 5] · **Encadrant :** [Nom] · **Établissement :** [École]

Nous comparons 15 variantes d'ensembles (bagging, boosting, stacking) sur 16 datasets médicaux et 6 métriques,
avec une évaluation plus rigoureuse que l'article (10 découpages, F1, SMOTE, tests de Friedman et Nemenyi),
une analyse d'explicabilité (permutation et SHAP) et une application Flask de démonstration.

## Contenu

```
projet_ensembles/
├── README.md                 ce fichier
├── REFERENCES.md             articles, datasets et documentation utilisés
├── requirements.txt          dépendances Python
├── Reproduction_Ensembles_Mahajan2024_final.ipynb   l'étude complète (13 sections)
└── app/                      application web de démonstration (Flask)
    ├── data_utils.py         chargement et nettoyage des datasets (repris du notebook)
    ├── train_models.py       entraîne et enregistre les modèles déployés
    ├── app.py                application Flask (prédiction + explication SHAP + API JSON)
    ├── templates/            pages HTML
    └── static/style.css
```

## 1. Installation

Prérequis : Python 3.10 ou plus récent (testé avec Python 3.13).

```bash
# 1. Créer un environnement virtuel (recommandé)
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# 2. Installer les dépendances
pip install -r requirements.txt
```

Avec Anaconda, on peut aussi ouvrir un « Anaconda Prompt » et lancer directement `pip install -r requirements.txt`.

## 2. Les données

Les 16 datasets sont **téléchargés automatiquement** au premier lancement du notebook, depuis Kaggle (`kagglehub`)
et le UCI Machine Learning Repository (`ucimlrepo`). Ils sont enregistrés dans `data/D1/` à `data/D16/`.

- La plupart des datasets Kaggle publics se téléchargent sans compte. Si un téléchargement échoue, créer un jeton
  Kaggle (*Settings → API → Create New Token*) et placer `kaggle.json` dans `~/.kaggle/` (Linux / macOS) ou
  `C:\Users\<nom>\.kaggle\` (Windows).
- En cas d'échec persistant, télécharger le CSV à la main depuis le lien indiqué dans `REFERENCES.md` et le placer
  dans `data/Dx/` : le notebook le retrouve automatiquement.

## 3. Exécuter le notebook

```bash
jupyter notebook Reproduction_Ensembles_Mahajan2024_final.ipynb
```

Puis *Kernel → Restart & Run All*.

- **Réglages :** tous dans la cellule de configuration (section 1). `RUN_NAME` nomme l'essai ; ses résultats
  sont enregistrés dans `results/raw_results_<RUN_NAME>.csv`.
- **Durée :** le calcul complet (16 datasets × 15 variantes × 10 découpages = 2 400 modèles) prend environ
  5 heures sur un ordinateur portable. Il est enregistré au fur et à mesure : en cas d'interruption, relancer
  la cellule de la section 6 reprend là où le calcul s'était arrêté. Une fois les résultats calculés, tout le
  notebook se réexécute en quelques minutes.
- **Test rapide :** `DEMO = True` exécute tout le notebook sur 3 petits jeux intégrés à scikit-learn, sans Internet.
  `FAST = True` réduit les grilles d'hyperparamètres.
- **Sorties :** `results/tables_<RUN_NAME>.xlsx` regroupe tous les tableaux (scores, comparaison avec l'article,
  tests statistiques, XAI).

Les dossiers `data/` et `results/` sont créés à côté du notebook. L'application Flask lit les données dans ce
même dossier `data/` : il n'y a rien à télécharger deux fois.

## 4. Lancer l'application Flask

L'application déploie le modèle **Extra Trees** (meilleure variante de notre étude) pour 4 maladies :
maladie cardiaque (D1), risque de décès après insuffisance cardiaque (D4), diabète (D9) et maladie
rénale chronique (D13).

```bash
cd app
python train_models.py      # une seule fois : entraîne les 4 modèles (moins d'une minute)
python app.py               # lance le serveur
```

Ouvrir ensuite <http://127.0.0.1:5000> dans un navigateur.

- `train_models.py` réutilise les données de `../data/` (téléchargées par le notebook, ou automatiquement
  si elles sont absentes). Un autre dossier peut être indiqué avec la variable d'environnement `DATA_DIR`.
- Pour chaque patient saisi, l'application affiche la probabilité de maladie, la décision selon un seuil
  réglable, et la contribution SHAP de chaque variable.
- Une **API JSON** est aussi disponible :

```bash
curl -X POST http://127.0.0.1:5000/api/predict/D9 \
     -H "Content-Type: application/json" \
     -d '{"Glucose": 180, "BMI": 38, "Age": 50, "threshold": 0.5}'
```

Avertissement : il s'agit d'un outil d'aide à la décision réalisé dans un cadre académique. Il n'a pas été validé
sur des données hospitalières et ne remplace pas l'avis d'un médecin.

## 5. Principaux résultats

| Métrique | Écart moyen avec l'article (sans D4, D14, D15) |
|---|---|
| Accuracy | −0,5 point |
| Recall | +0,8 point |
| F1 | −0,3 point |
| AUC | +5,6 points |
| AUPRC | +10,2 points |

- Meilleures variantes (rang moyen) : Extra Trees 4,6, Multi-Level Stacking 4,7, Two-Level Stacking 5,3.
- Tests de Friedman et Nemenyi : 11 variantes sur 15 sont statistiquement à égalité avec la meilleure.
- 43 résultats de l'article sont mathématiquement impossibles (accuracy de 100 % avec une AUC inférieure).

Le détail est dans le rapport final et dans le notebook (sections 7 à 12).
