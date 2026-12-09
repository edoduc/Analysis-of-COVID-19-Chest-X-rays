# Analyse de radiographies pulmonaires Covid-19

## Contexte

La pandémie de Covid-19 a renforcé le besoin d'outils de diagnostic rapides et
accessibles. Les radiographies pulmonaires constituent une source d'information
complémentaire aux tests PCR pour détecter les atteintes respiratoires.

## Objectif

Classifier automatiquement des radiographies pulmonaires selon quatre pathologies —
**Normal**, **COVID**, **Lung Opacity** et **Viral Pneumonia** — en comparant plusieurs
approches de computer vision, puis en interprétant les décisions du meilleur modèle.

## Méthode

Le projet s'appuie sur le dataset public
[COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)
(radiographies en niveaux de gris + masques de segmentation pulmonaire). La démarche
comprend :

- un **pré-traitement** des images (masquage pulmonaire, recadrage, redimensionnement,
  amélioration du contraste par CLAHE) ;
- une **approche machine learning** à partir de caractéristiques extraites (statistiques,
  LBP, HOG) avec SVM, KNN puis XGBoost ;
- une **approche deep learning** avec un ResNet-50 (transfer learning) et un CNN entraîné
  from scratch ;
- une analyse d'**interprétabilité** par Grad-CAM.

Le meilleur modèle est **ResNet-50**, qui sert de base à la démonstration.

## Technologies

- **Python 3.12**
- **uv** — gestion de l'environnement et des dépendances
- **PyTorch** / **torchvision** — deep learning (ResNet-50)
- **grad-cam** — interprétabilité
- **scikit-learn** / **XGBoost** — machine learning
- **OpenCV**, **scikit-image**, **Pillow**, **NumPy**, **pandas** — traitement d'images et de données
- **Streamlit** — application de présentation et de démonstration

## Installation

Le projet utilise [uv](https://docs.astral.sh/uv/) pour gérer Python et les dépendances.

1. Installer uv (une seule fois) :

```bash
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Linux / macOS
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Cloner le dépôt puis installer l'environnement :

```bash
git clone <url-du-depot>
cd Analysis-of-COVID-19-Chest-X-rays
uv sync
```

`uv sync` télécharge Python 3.12 si nécessaire, crée le dossier `.venv` et installe
les versions exactes listées dans `uv.lock`. Il n'est pas nécessaire d'activer
l'environnement manuellement.

> **PyTorch et GPU** : le projet est configuré pour PyTorch avec CUDA 12.6
> (index `pytorch-cu126` dans `pyproject.toml`). Prévoir environ 10 Go d'espace
> libre pour l'installation. Sans GPU NVIDIA, remplacer `cu126` par `cpu` dans
> l'URL de l'index et retirer le suffixe `+cu126` des versions de torch, puis
> relancer `uv lock && uv sync`.

Vérifier l'installation :

```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Récupérer les données suivies par DVC

Les fichiers `data/*.dvc` versionnés dans Git décrivent les données stockées sur
DagsHub : données brutes, jeux pré-traités (avec ou sans masques), caractéristiques
et manifeste des splits. Après avoir cloné le dépôt, exécutez ces étapes depuis sa
racine.

1. Installer DVC et les dépendances du projet :

```bash
uv sync --group dev
```

2. Créer le fichier local d'identifiants à partir du modèle :

```powershell
Copy-Item .dvc/config.local.example .dvc/config.local
```

Sous Linux ou macOS, utilisez plutôt :

```bash
cp .dvc/config.local.example .dvc/config.local
```

Ouvrez `.dvc/config.local` et renseignez `access_key_id` et `secret_access_key`
avec les identifiants fournis par DagsHub pour le stockage du dépôt. Le modèle du
projet indique que les deux valeurs utilisent le même token. Ce fichier est local,
ignoré par Git et ne doit jamais être commité.

3. Télécharger uniquement les données nécessaires à votre tâche. Par défaut,
   évitez `uv run dvc pull` sans cible : cette commande récupère tous les outputs DVC
   référencés par le commit courant et peut inclure `mlflow.db` et `mlartifacts`, soit
   plusieurs Go. Choisissez une commande ciblée :

```bash
# Deep learning sur les images pré-traitées avec masques
uv run dvc pull data/splits.csv.dvc data/processed.dvc

# ResNet50 sans masques
uv run dvc pull data/splits.csv.dvc data/processed_no_mask.dvc

# ML classique sans masques
uv run dvc pull data/splits.csv.dvc data/processed_no_mask.dvc data/features_no_mask.dvc

# ML classique avec masques
uv run dvc pull data/splits.csv.dvc data/processed.dvc data/features.dvc
```

Pour régénérer les données pré-traitées à partir des images originales, récupérez
aussi `data/raw.dvc`. Pour partager ou récupérer l'historique MLflow, suivez la
procédure dédiée dans le [guide développeur](./DEVELOPER.md) : ne téléchargez pas
la base et ses artifacts avec un pull global par inadvertance. Si vous souhaitez
volontairement récupérer tous les outputs DVC, y compris les artifacts MLflow, lancez
`uv run dvc pull` et prévoyez l'espace disque nécessaire.

4. Vérifier l'état local et, si nécessaire, la présence des données sur le remote.
   Exemple pour le jeu ResNet50 sans masques (reprenez les mêmes cibles que votre pull) :

```bash
uv run dvc status data/splits.csv.dvc data/processed_no_mask.dvc
uv run dvc status -c data/splits.csv.dvc data/processed_no_mask.dvc
```

## Lancer l'application

L'application de présentation est lancée dans Docker Compose avec l'API et Nginx.
Docker Desktop doit être démarré. Depuis PowerShell, à la racine du dépôt :

```powershell
winget install --id FiloSottile.mkcert -e
# Fermer puis rouvrir PowerShell après l'installation de mkcert.
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
.\nginx\generate-dev-cert.ps1
docker compose up --build -d
```

Le script installe la CA locale mkcert dans les autorités approuvées du profil
Windows et génère un certificat de développement pour `localhost`. Ouvrir
`https://localhost:8443`; les détails des services et des contrôles sont dans le
[guide développeur](./DEVELOPER.md).

## Utiliser la démonstration

L'application propose une démonstration de prédiction avec la version actuellement
promue `champion` dans MLflow :

1. Sélectionner un échantillon de démonstration ou importer une image PNG/JPG.
2. Lancer la prédiction; l'interface envoie l'image à l'API derrière Nginx et affiche
   la classe, les probabilités et la version précise du modèle utilisé.

---

## Guide Développeur / Data Scientist

Pour les développeurs et les data scientists souhaitant reproduire les entraînements de modèles, tester les différentes architectures de Machine Learning ou ajuster les hyperparamètres, veuillez consulter notre [Guide d'entraînement et de reproduction (DEVELOPER.md)](./DEVELOPER.md).
