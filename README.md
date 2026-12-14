# 🩻 Analyse et Classification de Radiographies Pulmonaires COVID-19

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.162-009688.svg?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.62-FF4B4B.svg?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED.svg?style=flat&logo=docker&logoColor=white)](https://www.docker.com/)
[![MLflow](https://img.shields.io/badge/MLflow-Registry-0194E2.svg?style=flat&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![DVC](https://img.shields.io/badge/Data-DVC-945DD6.svg?style=flat&logo=dvc&logoColor=white)](https://dvc.org/)
[![Tests](https://img.shields.io/badge/Tests-135%20passed-success.svg?style=flat&logo=pytest&logoColor=white)](./tests)

Système complet d'aide au diagnostic médical basé sur la vision par ordinateur, capable de classifier des radiographies thoraciques selon quatre pathologies respiratoires et d'expliquer ses décisions via des cartes d'activation thermique (**Grad-CAM**).

L'application est déployée sous forme d'une **architecture microservices de production haute disponibilité** : reverse proxy sécurisé Nginx (TLS, limitation de débit), API FastAPI (3 réplicas avec répartition de charge), registre de modèles MLflow et interface utilisateur Streamlit.

---

## ⚡ Démarrage Rapide (Tout lancer en un minimum de commandes)

Le projet est entièrement prêt à l'emploi. Vous pouvez lancer l'ensemble des services en **deux commandes** grâce à Docker Compose.

### Option 1 : Déploiement complet via Docker Compose (Recommandé)

Docker Desktop doit être démarré.

1. **Générer le certificat TLS local** (à exécuter une seule fois à la racine) :
   - **Sous Windows (PowerShell)** :
     ```powershell
     # Si mkcert n'est pas encore installé : winget install --id FiloSottile.mkcert -e (redémarrer le terminal ensuite)
     Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
     .\nginx\generate-dev-cert.ps1
     ```
   - **Sous Linux / macOS (OpenSSL)** :
     ```bash
     mkdir -p nginx/certs
     openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
       -keyout nginx/certs/privkey.pem \
       -out nginx/certs/fullchain.pem \
       -subj "/CN=localhost" \
       -addext "subjectAltName=DNS:localhost,IP:127.0.0.1"
     ```

2. **Démarrer l'ensemble de la stack** :
   ```bash
   docker compose up --build -d
   ```

3. **Accéder aux services** :
   | Service | URL d'accès | Description |
   | :--- | :--- | :--- |
   | 🌐 **Application Web (Streamlit)** | [`https://localhost:8443`](https://localhost:8443) | Interface de prédiction et d'exploration des résultats |
   | 📜 **Documentation API (Swagger)** | [`https://localhost:8443/api/docs`](https://localhost:8443/api/docs) | Spécification OpenAPI et test interactif des endpoints |
   | 🩺 **Healthcheck & Métadonnées** | [`https://localhost:8443/api/health`](https://localhost:8443/api/health) | État du service, version du modèle champion et tags |
   | 📊 **MLflow Tracking & Registry** | [`DagsHub MLflow`](https://dagshub.com/edoduc/Analysis-of-COVID-19-Chest-X-rays.mlflow) | Registre distant managé, versions et traçabilité des runs |

> **Arrêter les services** : `docker compose down`

---

### Option 2 : Lancement local sans Docker (Développement rapide avec `uv`)

Si vous préférez exécuter les composants localement en Python :

```bash
# 1. Installer uv (si non installé) et synchroniser l'environnement
uv sync

# 2. Configurer vos identifiants DagsHub dans .env (à partir du template .env.example)
# Le fichier .env contient MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME, MLFLOW_TRACKING_PASSWORD

# 3. Lancer l'API d'inférence (Terminal 1)
uv run uvicorn src.api.main:app --host 127.0.0.1 --port 8000

# 4. Lancer l'interface Streamlit (Terminal 2)
uv run streamlit run streamlit_app_v2/app.py
```

---

### Tester la prédiction immédiatement

Des radiographies de test prêtes à l'emploi sont incluses dans le dossier `data/demo_samples/` :
- **Via l'interface Web** : Rendez-vous sur `https://localhost:8443`, choisissez un exemple de démonstration parmi les 4 classes ou téléversez une image PNG/JPG, puis cliquez sur **Lancer la prédiction**.
- **Via la ligne de commande (`curl`)** :
  ```bash
  curl.exe --ssl-no-revoke -X POST https://localhost:8443/api/predict \
    -F "file=@data/demo_samples/COVID/COVID-1022.png"
  ```
  *Réponse JSON instantanée :*
  ```json
  {
    "prediction": "COVID",
    "confidence": 0.9842,
    "probabilities": {
      "COVID": 0.9842,
      "Lung_Opacity": 0.0121,
      "Normal": 0.0031,
      "Viral Pneumonia": 0.0006
    },
    "model": {
      "name": "covid_xray_classifier",
      "version": "2"
    }
  }
  ```

---

## 🎯 Contexte & Objectifs

La crise de la Covid-19 a mis en évidence le besoin d'outils de diagnostic rapides et fiables pour désengorger les services d'urgence et assister le personnel médical.

Ce projet vise à classifier automatiquement les radiographies thoraciques selon **4 classes diagnostiques** :
1. **Normal** : Poumons sains.
2. **COVID-19** : Atteintes pulmonaires caractéristiques du SARS-CoV-2 (opacités en verre dépoli bilatérales).
3. **Lung Opacity** : Opacités pulmonaires non spécifiques ou autres pneumopathies.
4. **Viral Pneumonia** : Pneumonies d'origine virale non-COVID.

Le jeu de données utilisé est le [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) comprenant **21 165 clichés radiographiques** avec masques de segmentation pulmonaire associés.

---

## 🏗️ Architecture du Système & Stack MLOps

Le système repose sur un découpage en microservices robuste, modulaire et découplé du modèle sous-jacent :

```text
               ┌────────────────────────────────────────────────────────┐
               │                     CLIENT WEB                         │
               │           (Navigateur / Appels d'API)                  │
               └───────────────────────────┬────────────────────────────┘
                                           │ HTTPS (Port 8443)
                                           ▼
┌───────────────────────────────────────────────────────────────────────────────────┐
│ NGINX (Point d'Entrée Sécurisé & Reverse Proxy)                                    │
│  • Terminaison TLS (certificat de dev / certbot en prod)                          │
│  • Redirection HTTP (8080) -> HTTPS (8443)                                       │
│  • Rate Limiting (5 req/s, burst 10) sur /api/predict                             │
│  • Load Balancing round-robin vers les réplicas de l'API                          │
└───────────────┬───────────────────────────────────────────┬───────────────────────┘
                │ Proxy WebSockets (/)                      │ Proxy HTTP (/api/*)
                ▼                                           ▼
┌───────────────────────────────┐           ┌───────────────────────────────────────┐
│ Streamlit v2 (UI Présentation)│           │ FastAPI (Inférence Stateless)         │
│  • Interface moderne          │           │  • 3 réplicas avec répartition        │
│  • Client HTTP de l'API       │           │  • Validation de l'image (format/taille)
│  • Aucun modèle chargé en RAM │           │  • Endpoints /health, /predict, /docs │
└───────────────┬───────────────┘           └───────────────────┬───────────────────┘
                │ Listener interne (Port 8081)                  │ models:/.../@champion
                └───────────────────────────────────────────────┤
                                                                ▼
                                            ┌───────────────────────────────────────┐
                                            │ DagsHub MLflow Server & S3 Artifacts  │
                                            │  • Modèle conteneurisé pyfunc         │
                                            │  • Alias @champion / @candidate       │
                                            │  • Registre managé multi-utilisateurs │
                                            └───────────────────────────────────────┘
```

### Principes clés de conception MLOps :
- **API agnostique du modèle (`pyfunc`)** : Le modèle enregistré dans MLflow encapsule l'ensemble du pipeline (décodage octets, redimensionnement, normalisation, inférence). L'API ne dépend d'aucune architecture spécifique.
- **Zéro interruption pour le changement de modèle** : Passer d'une architecture à une autre consiste simplement à réassigner l'alias `@champion` dans MLflow et à redémarrer les réplicas de l'API.
- **Traçabilité stricte du découpage** : Aucun entraînement n'est validé sans correspondance MD5 avec le split figé `data/splits.csv`.

---

## 📊 Modèles & Performances Comparatives

Une étude rigoureuse a été menée pour comparer des approches de **Machine Learning classique** (fondées sur des descripteurs d'images ingéniérés) et des architectures de **Deep Learning** (réseaux de neurones convolutifs).

### Synthèse des résultats sur le jeu de test figé (20% des données)

| Famille | Modèle / Configuration | Descripteurs / Entrée | F1-Score Macro | Précision (Accuracy) | Statut |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Deep Learning** | **ResNet-50 (Transfer Learning)** | Clichés bruts (224×224) | **0.938** | **96.1 %** | 🏆 **Champion** |
| Deep Learning | Custom CNN (from scratch) | Clichés bruts (224×224) | 0.908 | 91.2 % | Validé |
| Machine Learning | XGBoost | Stats + LBP + HOG | 0.844 | 85.1 % | Candidat ML |
| Machine Learning | SVM (Support Vector Machine) | Stats + LBP | 0.806 | 81.3 % | Évalué |
| Machine Learning | Random Forest | Stats + LBP + HOG | 0.803 | 80.8 % | Baseline ML |
| Machine Learning | KNN ($k=5$) | HOG | 0.742 | 75.6 % | Baseline |

### Explicabilité Médicale (Grad-CAM)
Pour garantir l'adoptabilité clinique, les décisions du modèle **ResNet-50** sont analysées avec la méthode **Grad-CAM** (*Gradient-weighted Class Activation Mapping*). Cette technique met en surbrillance les zones pulmonaires (lobes inférieurs, opacités bilatérales) ayant pesé dans la classification, assurant que le réseau s'appuie sur des marqueurs radiologiques réels et non sur des artefacts d'image.

---

## 📁 Structure du Projet

```text
Analysis-of-COVID-19-Chest-X-rays/
├── .dvc/                       # Configuration et pointeurs de stockage DVC (DagsHub)
├── config.json                 # Source unique de configuration (hyperparamètres, tailles, seuils)
├── docker-compose.yaml         # Orchestration des services (Nginx, API x3, Streamlit, MLflow)
├── Dockerfile                  # Image Docker optimisée pour l'API et MLflow
├── Dockerfile.streamlit        # Image Docker pour le frontend Streamlit
├── pyproject.toml              # Dépendances du projet gérées par uv
├── DEVELOPER.md                # Guide complet pour data scientists et développeurs
│
├── data/
│   ├── demo_samples/           # Échantillons de radiographies pour démonstration immédiate
│   ├── splits.csv.dvc          # Manifeste figé du découpage train/validation/test
│   └── *.dvc                   # Pointeurs DVC vers les datasets bruts et prétraités
│
├── nginx/
│   ├── default.conf            # Configuration Nginx (TLS, rate-limiting, load-balancing)
│   └── generate-dev-cert.ps1   # Script de génération du certificat de dev local
│
├── src/
│   ├── api/                    # Implémentation de l'API FastAPI (endpoints /health, /predict)
│   ├── models/                 # Définitions des architectures PyTorch (ResNet-50, CNN)
│   ├── serving/                # Wrapper PyFunc MLflow, contrat d'inférence et registre
│   ├── data_loader.py          # Chargement sécurisé des données selon le split figé
│   ├── preprocessing.py        # Pipeline de prétraitement (CLAHE, masquage, recadrage)
│   ├── feature_extraction_ml.py# Extraction de descripteurs statistiques, LBP et HOG
│   ├── train_ml.py             # Script d'entraînement des modèles ML classiques
│   ├── train_cnn.py            # Script d'entraînement local PyTorch
│   ├── promote_model.py        # CLI de gestion et promotion des versions (@champion)
│   └── evaluate.py             # Évaluation unifiée et génération des rapports
│
├── streamlit_app_v2/           # Frontend Streamlit (pages de prédiction, mlops, résultats)
├── reports/                    # Figures, matrices de confusion et rapport d'étude
└── tests/                      # Suite complète de tests unitaires et d'intégration (pytest)
```

---

## 📦 Données & Gestion DVC

Le projet utilise [DVC (Data Version Control)](https://dvc.org/) associé à un remote S3 sur [DagsHub](https://dagshub.com/) pour versionner les données volumineuses sans alourdir le dépôt Git.

- **Pour la démonstration & l'inférence** : Aucune commande DVC n'est requise. Les échantillons `data/demo_samples/` et le snapshot du modèle champion sont déjà inclus.
- **Pour reproduire l'entraînement complet** : Configurez vos identifiants DagsHub dans `.dvc/config.local` et téléchargez les cibles souhaitées :
  ```bash
  # Exemple : récupérer uniquement le split et les images prétraitées
  uv run dvc pull data/splits.csv.dvc data/processed_no_mask.dvc
  ```
  *(Tous les détails sont expliqués dans le [Guide Développeur](./DEVELOPER.md)).*

---

## 🧪 Tests & Qualité de Code

Le projet comporte une suite de **135 tests automatisés** validant l'ensemble de la chaîne : configuration, chargement des données, parité du prétraitement, contrat de serving, endpoints FastAPI et client Streamlit.

Pour exécuter l'ensemble des tests :
```bash
uv run --group test pytest
```

Pour lancer un test unitaire spécifique :
```bash
uv run --group test pytest tests/test_api.py -v
```

---

## 📖 Pour aller plus loin : Guide Développeur & MLOps

Pour reproduire les entraînements, lancer l'étude d'ablation, entraîner sur Google Colab ou configurer un certificat TLS de production, consultez le guide complet :

👉 **[Consulter le Guide Développeur (DEVELOPER.md)](./DEVELOPER.md)**
- **Reproduction du pipeline** (Prétraitement -> Features -> Modèles).
- **Entraînement Deep Learning** (Colab GPU et exécution locale).
- **MLflow Model Registry** (Contrôle de parité et promotion d'alias).
- **Configuration Nginx & Production** (Certificats réels, HSTS, dimensionnement des réplicas).
- **Synchronisation d'équipe** (Partage des snapshots de base MLflow via DVC).
