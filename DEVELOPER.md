# Guide d'entraînement et reproduction (Data Science)

Ce guide s'adresse aux développeurs et data scientists souhaitant reproduire l'entraînement de la suite Machine Learning ou modifier les hyperparamètres.

---

## 1. Configurations (`config.json`)

Le fichier `config.json` à la racine est l'unique source de vérité pour :
- **Prétraitement :** Les résolutions de redimensionnement (`image_size`, `model_image_size`).
- **Feature Extraction :** Paramètres pour LBP (`radius`, `method`) et HOG (`orientations`, `pixels_per_cell`, etc.).
- **Modèles :** Hyperparamètres d'entraînement pour SVM, Random Forest (`rf`), et XGBoost (`xgb`).

---

## 2. Pipeline de Reproduction (Fast-Forward)

Pour exécuter et reproduire l'entraînement des modèles de machine learning classiques, exécutez les commandes suivantes dans l'ordre:

### Étape 1 : Prétraitement des images brutes
Applique le pipeline de masquage, recadrage, ajustement du contraste (CLAHE) et sauvegarde dans `data/processed` :
```bash
python src/preprocessing.py
```

### Étape 2 : Split figé (`data/splits.csv`)
Le découpage est défini **uniquement** par `data/splits.csv` (colonnes
`split,class_name,image_path`, chemins relatifs à `data/processed`), versionné avec DVC :
train 70 % / validation 10 % / test 20 % (le test set est celui du ResNet-50).
```bash
uv run dvc pull data/splits.csv.dvc
```
- Tout accès aux données passe par `src.data_loader.DatasetLoader`
  (`load_split` pour le ML, `torch_dataset` pour le DL). Ne jamais re-splitter ailleurs.
- `DatasetLoader.fingerprint()` refuse de tourner si `splits.csv` ne correspond pas à
  `data/splits.csv.dvc` ; chaque run MLflow porte le tag `split_manifest_md5`.

### Étape 3 : Extraction des caractéristiques ML
Les features sont versionnées avec DVC : `uv run dvc pull data/features.dvc` suffit.
Pour les recalculer (stats / LBP / HOG, en 299×299 natif, une matrice par split :
`X_train_*`, `X_validation_*`, `X_test_*`) :
```bash
uv run python -m src.feature_extraction_ml
uv run dvc add data/features
```
`train_ml.py` et `evaluate.py` vérifient que les labels `y_<split>.npy` correspondent
ligne à ligne au split de `splits.csv`, et refusent sinon. Entraînement sur `train`,
réglage sur `validation`, score final sur `test`.

### Étape 4 : Entraînement des modèles
Entraînez un modèle spécifique sur les caractéristiques de votre choix :
```bash
# Random Forest
python src/train_ml.py --model rf --features stats hog

# Support Vector Machine (SVM)
python src/train_ml.py --model svm --features stats lbp hog

# XGBoost
python src/train_ml.py --model xgb --features stats hog
```

Chaque run journalise `val_*` (split `validation`) et `test_*` (split `test`). Si
`val_f1_macro` atteint le seuil (`registration.min_val_f1_macro` dans `config.json`,
0.75 par défaut, ou `--min-val-f1`), le modèle est enregistré dans MLflow avec son
extraction de caractéristiques (voir section 5). Une recette déjà enregistrée
(même modèle, mêmes hyperparamètres, mêmes features, mêmes données) n'est pas dupliquée.

Pour entraîner les modèles sur le jeu pré-traité sans masque, indiquez explicitement
les deux répertoires. Le serveur MLflow local Docker (`http://127.0.0.1:5000`) est
utilisé par défaut; `MLFLOW_TRACKING_URI` ou `--tracking-uri` permet de le remplacer.
Avant le premier entraînement sur ce jeu, récupérez les entrées nécessaires :

```powershell
uv run dvc pull data/splits.csv.dvc data/processed_no_mask.dvc data/features_no_mask.dvc
```

Dans PowerShell, les trois modèles peuvent être lancés dans une même expérience avec :

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
$features = @("stats", "lbp", "hog")
foreach ($model in @("rf", "svm", "xgb")) {
  uv run python -m src.train_ml --model $model --features $features `
    --features-dir data/features_no_mask `
    --processed-dir data/processed_no_mask `
    --exp_name XRay_NoMask_ML
}
```

Chaque run inclut les identifiants DVC des données de features et des images
pré-traitées. Les matrices et labels restent suivis par DVC, pas copiés dans MLflow.
Pour une étude d'ablation, `src.run_experiments` accepte aussi `--features-dir` et
`--processed-dir`.

Le service MLflow de `docker-compose.yaml` utilise `mlflow.db` et `mlartifacts/` à
la racine du dépôt. Ces deux sorties sont suivies par DVC et stockées sur le remote
DagsHub via `mlflow.db.dvc` et `mlartifacts.dvc`.

### Partager l'historique MLflow avec DVC

La base SQLite et ses artifacts sont partagés comme un snapshot DVC, pas fusionnés.
Une seule personne publie un état à la fois. Avant toute publication ou récupération,
arrêter MLflow : ne jamais copier ni versionner `mlflow.db` pendant que le serveur
écrit dedans. Un pull ne fusionne pas les historiques : selon l'état local, il peut
remplacer les fichiers suivis ou refuser le checkout. Publier ou sauvegarder d'abord
tout run local qui doit être conservé.

Pour publier l'état local sur le remote DVC DagsHub, exécutez depuis la racine du dépôt.
Le contrôle de `$LASTEXITCODE` est important dans PowerShell : n'enchaînez pas vers le
push si un `dvc add` a échoué.

```powershell
docker compose stop mlflow
if ($LASTEXITCODE -ne 0) { throw "Could not stop MLflow." }

try {
  uv run dvc add --force mlflow.db
  if ($LASTEXITCODE -ne 0) { throw "Could not snapshot mlflow.db." }

  uv run dvc add --force mlartifacts
  if ($LASTEXITCODE -ne 0) { throw "Could not snapshot mlartifacts." }

  uv run dvc push mlflow.db.dvc mlartifacts.dvc
  if ($LASTEXITCODE -ne 0) { throw "DVC push failed; do not share the pointer commit." }

  uv run dvc status -c mlflow.db.dvc mlartifacts.dvc
  if ($LASTEXITCODE -ne 0) { throw "Could not check the DVC remote state." }
}
finally {
  docker compose up -d mlflow
}
```

Vérifiez dans la sortie de `dvc status -c` que les deux cibles sont synchronisées.
Après un push DVC réussi, partagez les deux pointeurs dans le même commit Git, puis
publiez ce commit sur la branche partagée :

```powershell
git add mlflow.db.dvc mlartifacts.dvc
git commit -m "Update shared MLflow snapshot"
git push
```

Pour récupérer le snapshot, commencez par mettre à jour le dépôt Git afin d'obtenir
le commit contenant ces pointeurs. Vérifiez qu'aucun run local non publié ne doit être
conservé, puis arrêtez MLflow et tirez uniquement les deux cibles :

```powershell
docker compose stop mlflow
if ($LASTEXITCODE -ne 0) { throw "Could not stop MLflow." }

uv run dvc pull mlflow.db.dvc mlartifacts.dvc
if ($LASTEXITCODE -ne 0) { throw "DVC pull failed; MLflow remains stopped." }

docker compose up -d mlflow
if ($LASTEXITCODE -ne 0) { throw "Could not start MLflow after the pull." }
```

Si le pull échoue, laissez MLflow arrêté et corrigez l'erreur avant de le relancer.
Les identifiants DagsHub restent locaux dans `.dvc/config.local` et ne doivent pas
être commités. Le fichier modèle est `.dvc/config.local.example`.

### Étape 5 : Exécuter l'étude d'ablation globale
Pour lancer l'entraînement complet de toutes les combinaisons possibles de caractéristiques et de modèles et les enregistrer dans MLflow :
```bash
python src/run_experiments.py
```

---

## 3. Évaluation des Modèles

Une fois entraînés, évaluez les performances globales des modèles et générez les matrices de confusion sous `reports/` :

* **Modèle Machine Learning (ex. Random Forest) :**
  ```bash
  python src/evaluate.py --type ml --filename rf_stats_hog.joblib --features stats hog
  ```

* **Modèle Deep Learning (PyTorch ResNet-50) :**
  ```bash
  python src/evaluate.py --type deep --filename resnet50_best.pth
  ```

Les modèles deep sont toujours évalués sur le split `test` du manifeste (aucun repli
sur un split aléatoire).

* **Modèle Deep Learning Custom CNN (from scratch) :**
  ```bash
  uv run python src/evaluate.py --type deep --arch custom_cnn --filename custom_cnn/best_checkpoint.pt
  ```


---

## 4. Entraîner un modèle Deep Learning (Colab) sur le split figé

Entraînez sur `train`, faites l'early stopping sur `validation`, n'utilisez jamais `test`.
Dans Colab, après avoir copié `data/processed` et `data/splits.csv` :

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

# Reproductibilité : même ordre de mélange à chaque run, validation non mélangée.
torch.manual_seed(42)
g = torch.Generator().manual_seed(42)
dataloader_train = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=g)
dataloader_val = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# Vérifie que splits.csv est bien la version commitée dans DVC.
SPLIT_MD5 = hashlib.md5(open("data/splits.csv", "rb").read()).hexdigest()
```

Enregistrez la traçabilité dans le checkpoint, à côté de `model_state_dict` :
`split_manifest_md5`, `classes`, `img_size`, `seed`. `src/register_deep_models.py` refuse
un checkpoint dont `split_manifest_md5` ne correspond pas au `splits.csv` courant.

Dans le dépôt : `DatasetLoader().torch_dataset("train", transform)`.

---

### Entraînement local et inscription ResNet50 sans masques

Le script `src.train_cnn` reprend les hyperparamètres du notebook ResNet50 et
entraîne sur les splits figés de `data/splits.csv`, avec les images de
`data/processed_no_mask`. CUDA est utilisé automatiquement si PyTorch détecte
un GPU. L'entraînement et l'inscription sont deux étapes séparées :

Pour récupérer les entrées avant l'entraînement :

```powershell
uv run dvc pull data/splits.csv.dvc data/processed_no_mask.dvc
```

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
$env:PYTHONIOENCODING = "utf-8"

uv run python -m src.train_cnn `
  --processed-dir data/processed_no_mask `
  --experiment-name XRay_NoMask_ML `
  --tracking-uri $env:MLFLOW_TRACKING_URI `
  --device auto

uv run python -m src.register_no_mask_resnet50 `
  --checkpoint models/resnet50/resnet50_no_mask_best.pth `
  --processed-dir data/processed_no_mask `
  --experiment-name XRay_NoMask_ML `
  --tracking-uri $env:MLFLOW_TRACKING_URI `
  --device auto
```

L'inscription vérifie la lignée du checkpoint, teste la parité du modèle
empaqueté et mesure la chaîne sur les images brutes sans masque. Elle crée une
version de `covid_xray_classifier` avec l'alias `candidate`; répéter la commande
pour les mêmes poids et le même split ne crée pas de doublon. L'API utilise
`@champion` par défaut. Après examen des métriques :

```powershell
uv run python -m src.promote_model --list
uv run python -m src.promote_model --version <version>
```

La promotion déplace manuellement `@champion`; redémarrez ensuite l'API pour
qu'elle charge cette version.

## 5. Modèles servis : registre MLflow et API

Tous les modèles (DL et ML) sont des versions d'un seul modèle enregistré,
**`covid_xray_classifier`**. Chaque version est un modèle MLflow *pyfunc*
(`src/serving/pyfunc_models.py`) qui contient toute la chaîne :
octets de l'image brute → prétraitement du projet (sans masque pulmonaire) →
transformation ou extraction de caractéristiques du modèle → modèle →
une probabilité par classe. L'API ne connaît donc aucune architecture.

Avant d'enregistrer une version, `src/serving/registry.py` :
* recharge le modèle empaqueté et vérifie qu'il redonne exactement les prédictions
  de test du run (contrôle de parité) ; sinon rien n'est enregistré ;
* journalise `serving_test_*` : la chaîne complète sur les images **brutes** du split
  `test`, sans masque, c'est-à-dire ce que l'API verra réellement ;
* crée la version avec ses tags de traçabilité (`model_family`, `split_manifest_md5`,
  `artifact_sha256`, `contract_version`, ...) et l'alias `candidate`.

```bash
# Modèles DL entraînés sur Colab (ResNet-50, CNN)
uv run src/register_deep_models.py

# Lister les versions, puis choisir celle que l'API sert (choix manuel, sur la validation)
uv run python -m src.promote_model --list
uv run python -m src.promote_model --version 3

# Lancer l'API (sert covid_xray_classifier@champion par défaut)
uv run uvicorn src.api.main:app
```

Variables d'environnement (`.env`) :
* `MLFLOW_TRACKING_URI` : serveur MLflow ;
* `MODEL_URI` (optionnel) : par défaut `models:/covid_xray_classifier@champion` ;
* `MAX_UPLOAD_MB` (optionnel, 10 par défaut) ;
* `XRAY_DEVICE` (optionnel) : `cpu` ou `cuda` pour forcer le périphérique d'inférence.

Changer de modèle servi = déplacer l'alias `champion` puis redémarrer l'API.
Modifier le prétraitement ou le format d'entrée/sortie impose d'incrémenter
`CONTRACT_VERSION` (`src/serving/pyfunc_models.py`) et de réenregistrer les modèles.

## 6. API derrière Nginx : HTTPS et réplicas

Nginx est le point d'entrée de l'API. Il termine TLS et répartit les requêtes vers
les conteneurs du service `api` via le DNS Docker. Seule l'API est répliquée; MLflow
reste une instance unique, notamment parce que son backend actuel est SQLite. La
nouvelle interface Streamlit est servie par Nginx sur `/`; ses requêtes d'inférence
passent par un listener interne Nginx pour utiliser le même load balancer. Chaque
réplica API charge le modèle au démarrage; après une promotion MLflow, recréez les
réplicas pour qu'ils chargent le nouvel alias.

### Développement local

Le certificat mkcert est signé par une CA locale installée dans les autorités
approuvées du profil Windows. Il est ignoré par Git et réservé au développement
local. Depuis PowerShell à la racine, installez mkcert, puis fermez et rouvrez
PowerShell avant de générer le certificat :

```powershell
winget install --id FiloSottile.mkcert -e
# Fermer puis rouvrir PowerShell après l'installation de mkcert.
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
.\nginx\generate-dev-cert.ps1
docker compose up --build -d
```

L'interface est disponible sur `https://localhost:8443`; le port HTTP local `8080`
redirige vers HTTPS. L'API est accessible sous `/api/` (par exemple `/api/health`);
le listener `8081` utilisé par Streamlit reste interne au réseau Docker et n'est pas
publié sur l'hôte. Pour les contrôles locaux avec curl, `--ssl-no-revoke` désactive
uniquement la vérification de révocation, non disponible pour ce certificat de développement :

```powershell
curl.exe --ssl-no-revoke https://localhost:8443/api/health
curl.exe -I http://localhost:8080/
docker compose ps
docker compose logs --tail=100 nginx api
```

Dans les logs Nginx, `upstream=` indique l'adresse du réplica ayant traité la
requête; envoyez plusieurs requêtes vers `/api/health` pour observer leur distribution.
Le healthcheck de chaque API vérifie `/health`, donc que l'application et son modèle
sont chargés avant que Compose ne considère le conteneur sain.

L'image API installe uniquement les dépendances d'inférence listées dans
`requirements-api.txt`; PyTorch et Torchvision viennent de l'index CPU. Les outils
d'entraînement, notebooks, Grad-CAM et Streamlit restent dans les dépendances complètes
du projet gérées par `pyproject.toml` et `uv.lock`.

### Déploiement avec un certificat valide

Placez le certificat complet du domaine dans `nginx/certs/fullchain.pem` et sa clé
privée dans `nginx/certs/privkey.pem`. Ne commitez jamais ces fichiers. Configurez
les variables d'environnement avant de démarrer Compose :

```powershell
$env:NGINX_BIND_ADDRESS = "0.0.0.0"
$env:NGINX_HTTP_HOST_PORT = "80"
$env:NGINX_TLS_HOST_PORT = "443"
$env:NGINX_SERVER_NAME = "api.example.org"
$env:NGINX_HSTS_MAX_AGE = "31536000"
docker compose up -d mlflow api nginx
```

Remplacez `api.example.org` par le nom présent dans le certificat et n'activez HSTS
qu'une fois HTTPS fonctionnel sur tous les hôtes concernés. Ouvrez uniquement les
ports nécessaires dans le pare-feu. Si un load balancer de confiance est placé devant
Nginx, configurez explicitement ses plages IP comme proxies de confiance avant de
modifier la gestion de l'adresse cliente; ne faites jamais confiance à un
`X-Forwarded-For` fourni directement par un client.

Avant la mise en service, exécutez les contrôles de configuration et les requêtes de
base :

```powershell
docker compose config
docker compose exec nginx nginx -t
curl.exe -I "http://$($env:NGINX_SERVER_NAME)/"
curl.exe "https://$($env:NGINX_SERVER_NAME)/api/health"
```

Testez également une requête `/predict`, une image trop volumineuse (413), la limite
de débit (429), l'arrêt puis le retour d'un réplica, et la distribution `upstream=`
dans les logs. Mesurez latence, erreurs, CPU et mémoire avec des images représentatives
avant de choisir le nombre de réplicas; chaque conteneur charge son propre modèle.
