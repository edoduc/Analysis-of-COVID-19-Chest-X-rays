# 🛠️ Guide Développeur & Data Science (Reproduction & MLOps)

Ce guide s'adresse aux développeurs et data scientists souhaitant reproduire l'intégralité du pipeline d'entraînement (Machine Learning classique et Deep Learning), modifier les hyperparamètres, gérer le cycle de vie des modèles dans MLflow, ou exploiter l'infrastructure de déploiement Nginx/FastAPI.

---

## Sommaire

1. [Environnement de Développement & Prérequis](#1-environnement-de-développement--prérequis)
2. [Source Unique de Configuration (`config.json`)](#2-source-unique-de-configuration-configjson)
3. [Gestion des Données & Split Figé (Garantie de non-fuite)](#3-gestion-des-données--split-figé-garantie-de-non-fuite)
4. [Pipeline de Reproduction : Prétraitement & Descripteurs ML](#4-pipeline-de-reproduction--prétraitement--descripteurs-ml)
5. [Entraînement des Modèles Machine Learning Classiques](#5-entraînement-des-modèles-machine-learning-classiques)
6. [Entraînement Deep Learning (Colab & Local) & Évaluation](#6-entraînement-deep-learning-colab--local--évaluation)
7. [Registre MLflow, Contrat de Service (`pyfunc`) & Promotion](#7-registre-mlflow-contrat-de-service-pyfunc--promotion)
8. [Déploiement Nginx, TLS & Load Balancing](#8-déploiement-nginx-tls--load-balancing)
9. [Suivi des Expériences & Registre DagsHub MLflow](#9-suivi-des-expériences--registre-dagshub-mlflow)

---

## 1. Environnement de Développement & Prérequis

### 1.1 Prérequis système
- **Python 3.12**
- **uv** (gestionnaire de packages et d'environnements virtuel ultra-rapide) :
  - Windows : `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
  - Linux / macOS : `curl -LsSf https://astral.sh/uv/install.sh | sh`
- **Docker Desktop** (pour exécuter la stack complète Nginx, API, MLflow, Streamlit)
- *(Optionnel)* Carte graphique NVIDIA avec pilotes compatibles CUDA 12.6 pour l'accélération matérielle locale.

### 1.2 Installation de l'environnement complet
Clonez le dépôt et installez l'ensemble des dépendances (y compris les groupes `dev`, `notebooks` et `test`) :

```bash
git clone <url-du-depot>
cd Analysis-of-COVID-19-Chest-X-rays

# Synchronise Python 3.12, le venv et tous les groupes de dépendances
uv sync --group dev --group test

# Configurer les identifiants DagsHub MLflow
cp .env.example .env
# Renseigner MLFLOW_TRACKING_USERNAME et MLFLOW_TRACKING_PASSWORD dans .env
```

> **PyTorch et GPU / CPU :** Par défaut, `pyproject.toml` référence l'index CUDA 12.6 (`pytorch-cu126`). Sur une machine sans GPU dédié, l'exécution bascule automatiquement sur le processeur (CPU) pour les tests et l'inférence. Pour une installation légère 100% CPU, remplacez `cu126` par `cpu` dans `pyproject.toml` et exécutez `uv lock && uv sync`.

### 1.3 Validation immédiate des tests
Vérifiez l'intégrité de la suite logicielle (135 tests unitaires et d'intégration) :
```bash
uv run --group test pytest
```

---

## 2. Source Unique de Configuration (`config.json`)

Le fichier `config.json` situé à la racine constitue l'unique source de vérité (*Single Source of Truth*) pour l'ensemble du projet :

```json
{
    "image_size": 299,
    "model_image_size": 224,

    "paths": {
        "raw_data_dir": "data/raw/COVID-19_Radiography_Dataset"
    },

    "feature_extraction": {
        "lbp": {
            "radius": 3,
            "method": "uniform"
        },
        "hog": {
            "hog_image_size": [160, 160],
            "orientations": 9,
            "pixels_per_cell": [32, 32],
            "cells_per_block": [2, 2],
            "block_norm": "L2-Hys"
        }
    },

    "registration": {
        "min_val_f1_macro": 0.75
    },

    "models": {
        "seed": 42,
        "test_size": 0.2,
        "svm": { "kernel": "rbf", "class_weight": "balanced", "random_state": 42 },
        "rf": { "n_estimators": 100, "class_weight": "balanced", "random_state": 42 },
        "xgb": { "n_estimators": 150, "learning_rate": 0.1, "max_depth": 4, "random_state": 42 }
    }
}
```

- **`image_size` & `model_image_size`** : Définissent respectivement la résolution native de prétraitement (299×299) et la résolution d'entrée pour les réseaux convolutifs (224×224).
- **`feature_extraction`** : Hyperparamètres pour les motifs binaires locaux (LBP) et les histogrammes de gradients orientés (HOG).
- **`registration.min_val_f1_macro`** : Seuil minimal de F1-macro en validation (0.75) requis pour enregistrer automatiquement un modèle dans MLflow.
- **`models`** : Graine aléatoire commune (`seed: 42`) et hyperparamètres des algorithmes classiques.

---

## 3. Gestion des Données & Split Figé (Garantie de non-fuite)

### 3.1 Découpage garanti sans fuite (`data/splits.csv`)
Pour éviter toute fuite de données (*data leakage*) et assurer une comparabilité stricte entre toutes les expériences (ML classique et Deep Learning), le découpage est figé dans le fichier `data/splits.csv` (suivi par DVC via `data/splits.csv.dvc`) :
- **Train (70 %)** : Apprentissage des paramètres.
- **Validation (10 %)** : Réglage des hyperparamètres et early stopping.
- **Test (20 %)** : Évaluation finale non biaisée (strictement identique pour ResNet-50 et le ML).

Tout accès aux données s'effectue exclusivement par la classe `DatasetLoader` (`src/data_loader.py`) :
- `DatasetLoader.load_split()` pour les modèles Machine Learning.
- `DatasetLoader.torch_dataset()` pour les tenseurs PyTorch.

> **Garantie d'intégrité :** La méthode `DatasetLoader.fingerprint()` vérifie systématiquement que le fichier local `splits.csv` correspond à l'empreinte MD5 suivie par DVC. Chaque run MLflow enregistre le tag `split_manifest_md5` garantissant la traçabilité.

### 3.2 Configuration DVC (DagsHub S3 Remote)
Pour télécharger les datasets complets depuis le stockage distant DagsHub :

1. Copier le modèle d'identifiants locaux :
   - **PowerShell** : `Copy-Item .dvc/config.local.example .dvc/config.local`
   - **Linux / macOS** : `cp .dvc/config.local.example .dvc/config.local`
2. Ouvrir `.dvc/config.local` et renseigner votre token DagsHub :
   ```ini
   ['remote "dagshub"']
       access_key_id = <VOTRE_TOKEN_DAGSHUB>
       secret_access_key = <VOTRE_TOKEN_DAGSHUB>
   ```
3. Télécharger les cibles spécifiques selon vos besoins :
   ```bash
   # Manifeste des splits (indispensable pour tout entraînement)
   uv run dvc pull data/splits.csv.dvc

   # Images pré-traitées avec masques (Deep Learning standard)
   uv run dvc pull data/processed.dvc

   # Images pré-traitées sans masques (ResNet-50 sans masque)
   uv run dvc pull data/processed_no_mask.dvc

   # Matrices de caractéristiques ML pré-extraites (stats, LBP, HOG)
   uv run dvc pull data/features.dvc
   ```

---

## 4. Pipeline de Reproduction : Prétraitement & Descripteurs ML

Pour régénérer les données et les matrices de caractéristiques depuis l'origine :

### Étape 1 : Prétraitement des images brutes
Applique le masquage pulmonaire, le recadrage sur la boîte englobante, le redimensionnement et l'égalisation adaptative du contraste (CLAHE) :
```bash
uv run python src/preprocessing.py
```
Les images traitées sont sauvegardées dans `data/processed/`. Pour générer la variante sans masquage pulmonaire :
```bash
uv run python src/preprocessing.py --no-mask --output-dir data/processed_no_mask
```

### Étape 2 : Extraction des descripteurs Machine Learning
Extrait les caractéristiques statistiques (moyenne, écart-type, percentiles), les motifs de texture LBP et les contours HOG :
```bash
uv run python -m src.feature_extraction_ml
```
Cette commande produit les matrices `X_train_*`, `X_validation_*`, `X_test_*` ainsi que les vecteurs d'étiquettes correspondants dans `data/features/`.

---

## 5. Entraînement des Modèles Machine Learning Classiques

### 5.1 Entraînement unitaire par modèle et descripteurs
Le script `src/train_ml.py` entraîne un algorithme sur une combinaison choisie de descripteurs et l'enregistre dans MLflow si le score `val_f1_macro` dépasse le seuil configuré :

```bash
# Random Forest sur statistiques et HOG
uv run python src/train_ml.py --model rf --features stats hog

# Support Vector Machine (SVM) sur stats, LBP et HOG
uv run python src/train_ml.py --model svm --features stats lbp hog

# XGBoost sur statistiques et LBP
uv run python src/train_ml.py --model xgb --features stats lbp
```

### 5.2 Entraînement sur le jeu sans masque pulmonaire
Pour entraîner les modèles sur des images complètes non masquées (les identifiants MLflow sont automatiquement chargés depuis `.env`). L'expérience MLflow suit le jeu de données : `XRay_Masked` pour `data/features`, `XRay_NoMask` pour `data/features_no_mask` (ML et DL confondus) ; `--exp_name` ne sert qu'à forcer une autre expérience.
```powershell
$features = @("stats", "lbp", "hog")

foreach ($model in @("rf", "svm", "xgb")) {
  uv run python -m src.train_ml --model $model --features $features `
    --features-dir data/features_no_mask
}
```

### 5.3 Étude d'ablation globale
Pour exécuter automatiquement toutes les combinaisons possibles de descripteurs (`stats`, `lbp`, `hog`, `stats+lbp`, `stats+hog`, `lbp+hog`, `stats+lbp+hog`) sur l'ensemble des algorithmes :
```bash
uv run python src/run_experiments.py
```

---

## 6. Entraînement Deep Learning (Colab & Local) & Évaluation

### 6.1 Entraînement Colab sur le split figé
Pour entraîner les modèles profonds sur GPU cloud (Google Colab), copiez `data/processed` et `data/splits.csv`, puis appliquez le découpage strict :

```python
import hashlib
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

PROCESSED = Path("data/processed")
splits = pd.read_csv("data/splits.csv")

def split_dataset(split, transform):
    folder = ImageFolder(PROCESSED, transform=transform)
    index = {Path(p).relative_to(PROCESSED).as_posix(): i for i, (p, _) in enumerate(folder.samples)}
    paths = sorted(splits.loc[splits["split"] == split, "image_path"])
    return Subset(folder, [index[p] for p in paths])

train_ds = split_dataset("train", train_transforms)
val_ds = split_dataset("validation", eval_transforms)

# Reproductibilité stricte
torch.manual_seed(42)
g = torch.Generator().manual_seed(42)
dataloader_train = DataLoader(train_ds, batch_size=32, shuffle=True, generator=g)
dataloader_val = DataLoader(val_ds, batch_size=32, shuffle=False)

# Vérification de non-fuite via l'empreinte MD5
SPLIT_MD5 = hashlib.md5(open("data/splits.csv", "rb").read()).hexdigest()
```

Le checkpoint généré doit inclure `model_state_dict`, `split_manifest_md5`, `classes` et `seed`.

### 6.2 Entraînement local ResNet-50 sans masques (`src.train_cnn`)
Pour réentraîner ResNet-50 localement sur les clichés sans masque :
```powershell
uv run python -m src.train_cnn `
  --processed-dir data/processed_no_mask `
  --device auto
```

### 6.3 Évaluation et rapports de performance (`src/evaluate.py`)
Pour évaluer un modèle sauvegardé sur le jeu de test figé et générer la matrice de confusion sous `reports/` :

```bash
# Évaluation d'un modèle Machine Learning
uv run python src/evaluate.py --type ml --filename rf_stats_hog.joblib --features stats hog

# Évaluation du ResNet-50 champion
uv run python src/evaluate.py --type deep --filename resnet50_best.pth

# Évaluation du Custom CNN (from scratch)
uv run python src/evaluate.py --type deep --arch custom_cnn --filename custom_cnn/best_checkpoint.pt
```

---

## 7. Registre MLflow, Contrat de Service (`pyfunc`) & Promotion

### 7.1 Architecture Pyfunc et Contrat de Service
Tous les modèles déployables partagent un unique modèle enregistré dans MLflow : **`covid_xray_classifier`**. Chaque version est encapsulée dans un wrapper MLflow *pyfunc* (`src/serving/pyfunc_models.py`) qui prend en charge l'intégralité du pipeline d'inférence :
$$\text{Octets bruts (PNG/JPG)} \xrightarrow{\text{décodage}} \text{Image N&B} \xrightarrow{\text{normalisation/CLAHE}} \text{Inférence modèle} \xrightarrow{} \text{Probabilités par classe}$$

L'API FastAPI est ainsi **100 % agnostique de l'architecture** (elle ne sait pas si elle sert un SVM ou un ResNet-50).

### 7.2 Inscription des modèles dans MLflow
Un seul script inscrit les checkpoints Deep Learning entraînés hors du dépôt (Colab, `src.train_cnn`, etc.) : `src.register_model`. L'architecture est le nom du dossier, et un sous-dossier `no_mask` indique un modèle entraîné sans masques :
```powershell
# Entraîné sur les images masquées -> évalué sur data/processed, expérience XRay_Masked
uv run python -m src.register_model --checkpoint models/resnet50/resnet50_best.pth

# Entraîné sans masques -> évalué sur data/processed_no_mask, expérience XRay_NoMask
uv run python -m src.register_model --checkpoint models/custom_cnn/no_mask/best_checkpoint.pt

# Ailleurs : préciser l'architecture et le jeu de données
uv run python -m src.register_model --checkpoint C:/tmp/w.pt --arch resnet50 --data-variant no_mask
```
Un checkpoint déjà inscrit (mêmes poids, même split, même jeu de données) est ignoré. Dans Airflow, déposer le fichier dans `models/` suffit (DAG `register_new_deep_checkpoints`).

Avant toute inscription, le script exécute un **contrôle de parité** : il recharge le modèle empaqueté et vérifie qu'il reproduit au bit près les prédictions du split de test. Il journalise ensuite la métrique `serving_test_f1_macro` mesurée sur les images brutes sans masque.

### 7.3 Gestion des alias et promotion du Champion (`src.promote_model`)
La mise en production d'un modèle est une décision explicite et contrôlée :

```bash
# 1. Lister toutes les versions enregistrées et leurs métriques
uv run python -m src.promote_model --list

# 2. Promouvoir une version au statut @champion
uv run python -m src.promote_model --version 2

# 3. Assigner l'alias @candidate pour les tests préliminaires
uv run python -m src.promote_model --version 13 --alias candidate
```

Après avoir déplacé l'alias `@champion`, redémarrez les conteneurs API pour qu'ils chargent immédiatement la nouvelle version :
```bash
docker compose restart api
```

---

## 8. Déploiement Nginx, TLS & Load Balancing

### 8.1 Architecture de reverse proxy Nginx
Dans Docker Compose, Nginx assure :
- La **terminaison TLS** (HTTPS sécurisé sur le port `8443`).
- La **redirection automatique** de HTTP (`8080`) vers HTTPS (`8443`).
- La **protection anti-abus** par limitation de débit (`limit_req_zone` : 5 req/s avec burst de 10 sur `/api/predict`).
- L'**équilibrage de charge** (*round-robin*) vers les 3 réplicas du service `api`.
- Le **routage interne** sur le port `8081` pour que Streamlit interroge l'API via le même répartiteur sans sortir du réseau Docker.

### 8.2 Certificat local de développement (mkcert)
Le script `nginx/generate-dev-cert.ps1` installe une autorité de certification (CA) locale de confiance et émet un certificat pour `localhost` :

```powershell
winget install --id FiloSottile.mkcert -e
# Fermer puis rouvrir le terminal après installation
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
.\nginx\generate-dev-cert.ps1
docker compose up --build -d
```

### 8.3 Déploiement en production avec certificat de domaine
Pour un déploiement public avec un certificat délivré par Let's Encrypt ou votre autorité :
1. Déposez la chaîne complète dans `nginx/certs/fullchain.pem` et la clé privée dans `nginx/certs/privkey.pem`.
2. Définissez les variables d'environnement appropriées :
   ```bash
   export NGINX_BIND_ADDRESS="0.0.0.0"
   export NGINX_HTTP_HOST_PORT="80"
   export NGINX_TLS_HOST_PORT="443"
   export NGINX_SERVER_NAME="radiologie.mondomaine.org"
   export NGINX_HSTS_MAX_AGE="31536000"
   docker compose up -d mlflow api nginx streamlit
   ```

### 8.4 Commandes d'inspection et surveillance
```powershell
# Vérifier l'état de santé des conteneurs
docker compose ps

# Inspecter la répartition de charge dans les logs Nginx
docker compose logs --tail=50 -f nginx

# Tester la réponse de l'API à travers Nginx
curl.exe --ssl-no-revoke https://localhost:8443/api/health
```

---

## 9. Suivi des Expériences & Registre DagsHub MLflow

Le suivi des entraînements et le registre des modèles sont centralisés sur le serveur **MLflow managé par DagsHub** :
`https://dagshub.com/edoduc/Analysis-of-COVID-19-Chest-X-rays.mlflow`

Cette architecture remplace avantageusement le stockage local SQLite et supprime les problèmes d'écritures concurrentes et de verrous :
- **Multi-utilisateurs et distribué** : Les collègues, conteneurs Docker et notebooks Colab écrivent directement dans le même serveur sans collision.
- **Stockage d'artefacts S3 haute disponibilité** : Les poids de modèles et les artefacts d'inférence sont stockés sur le bucket S3 de DagsHub.
- **Zéro maintenance locale** : Plus besoin de snapshots DVC complexes pour `mlflow.db` ni d'arrêts de conteneurs.

### 9.1 Configuration de l'accès (`.env`)
Renseignez vos identifiants DagsHub dans le fichier `.env` à la racine :
```env
MLFLOW_TRACKING_URI=https://dagshub.com/edoduc/Analysis-of-COVID-19-Chest-X-rays.mlflow
MLFLOW_TRACKING_USERNAME=<votre_nom_utilisateur_dagshub>
MLFLOW_TRACKING_PASSWORD=<votre_token_dagshub>
```

Ces variables sont automatiquement chargées par tous les scripts Python (`load_dotenv()`) ainsi que par les services `api` et `streamlit` dans Docker Compose.

### 9.2 Utilisation et requêtes
```bash
# Lister l'ensemble des modèles et métriques enregistrés sur DagsHub
uv run python -m src.promote_model --list

# Promouvoir une version spécifique vers l'alias champion
uv run python -m src.promote_model --version 31 --alias champion

# Lancer un run d'ablation ML directement tracé sur DagsHub
uv run python src/run_experiments.py
```

### 9.3 Script de migration et synchronisation (`scripts/migrate_to_dagshub.py`)
Le script `scripts/migrate_to_dagshub.py` a été développé pour transférer l'intégralité de l'historique d'une base SQLite locale vers le serveur distant DagsHub :
- Migration des 3 expériences alors actives (`Deep_Model_Registry`, `XRay_Ablation_Study`, `XRay_NoMask_ML`), depuis réorganisées en deux expériences `XRay_Masked` et `XRay_NoMask`.
- Migration de l'ensemble des runs (paramètres, métriques avec historique des époques, tags, artefacts).
- Inscription séquentielle des modèles et de toutes leurs versions (`covid_xray_classifier`, `custom_cnn_xray`, `resnet50_xray`).
- Attribution des alias (`@champion`, `@candidate`).
- Idempotence et reprise automatique en cas de coupure réseau.

