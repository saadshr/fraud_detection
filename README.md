# 🛡️ Smart Fraud Detection

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-306998?style=for-the-badge&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-984400?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-993B35?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-00776D?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-B51E40?style=for-the-badge&logo=streamlit&logoColor=white)

[Installation](#installation-sur-windows) · [Entraînement](#entraîner-et-évaluer-le-modèle) · [Démo dans VS Code](#lancer-la-démo-dans-vs-code) · [Captures](#captures-décran) · [Résultats](#résultats)

---

Projet de détection de fraude à la carte bancaire. Il compare une régression logistique, une forêt aléatoire et XGBoost, puis expose le modèle retenu via FastAPI et un tableau de bord Streamlit.

Le jeu de données d'origine contient 284 807 transactions anonymisées, dont 492 fraudes. [Credit Card Fraud Detection sur Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud/)

## Installation sur Windows

Depuis le dossier qui contient les dépôts, cloner le projet si nécessaire, puis ouvrir PowerShell à la racine du dépôt. Utiliser Python 3.11 ou 3.12.

```powershell
git clone https://github.com/saadshr/fraud_detection.git
Set-Location fraud_detection
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data/raw
```

Télécharger et extraire `creditcard.csv` depuis Kaggle, puis placer le fichier dans `data/raw/creditcard.csv`. Git ignore les données, les modèles et les graphiques générés.

## Entraîner et évaluer le modèle

```powershell
.\.venv\Scripts\python.exe src/02_data_cleaning.py
New-Item -ItemType Directory -Force outputs
.\.venv\Scripts\python.exe src/05_train_models.py
.\.venv\Scripts\python.exe src/06_evaluate.py
```

Le script de préparation crée les fichiers d'entraînement et de test sous le repertoire `data/processed/`. Il applique SMOTE au jeu d'entraînement. Le script d'entraînement affiche la précision, le rappel, le score F1 et la ROC-AUC, puis écrit dans `models/fraud_model.pkl` le modèle qui obtient le meilleur F1 sur le jeu de test. Le script d'évaluation produit `outputs/05_evaluation.png`.

Pour explorer les données, utiliser `src/01_data_exploration.py`, `src/03_eda.py` ou le [notebook d'exploration](notebooks/01_exploration.ipynb). Le script `src/04_feature_engineering.py` génère des CSV supplémentaires. L'entraînement actuel lit `X_train.csv` et `X_test.csv`.

## Lancer la démo dans VS Code

1. Dans VS Code, ouvrir le dossier `fraud_detection` via **Fichier → Ouvrir le dossier**.
2. Ouvrir **Terminal → Nouveau terminal**. Après la préparation des données et l’entraînement, lancer Streamlit depuis la racine du projet.

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

3. Garder le terminal ouvert et ouvrir [localhost:8501](http://localhost:8501) dans le navigateur. Utiliser `Ctrl+C` dans le terminal pour arrêter le serveur.

Sur une installation où les dépendances sont déjà disponibles avec `python`, la commande `python -m streamlit run dashboard/app.py` fonctionne aussi.

### Vérifier la page

Le tableau de bord **Sentinel** comporte cinq vues accessibles dans la barre latérale :

1. **Executive overview** : volumes du jeu de test, fraudes réelles, rappel, activité horaire et qualité du modèle.
2. **Fraud analytics** : filtres par classe réelle et décision du modèle, distributions normalisées par classe, exploration des variables et export CSV des transactions filtrées.
3. **Model performance** : précision, rappel, F1, ROC-AUC, courbes ROC et précision–rappel, matrice de confusion et rapport de classification.
4. **Transaction prediction** : choisir **Legitimate example** ou **Fraud example**, puis **Analyze transaction**. Le mode **Manual input** accepte exactement 30 valeurs déjà prétraitées dans l’ordre affiché. Une ligne de `X_test.csv` sans en-tête fournit un exemple valide ; `1, 2`, `NaN` et l’infini sont rejetés.
5. **Model explainability** : importance native des variables, nombre de variables affichées et export. SHAP reste facultatif et n’est utilisé que s’il est déjà installé.

Les métriques sont recalculées à partir du modèle sauvegardé et du jeu de test, sans modifier `model.predict()`. Les montants en euros et le temps écoulé ne sont affichés qu’après réconciliation de chaque variable et classe du jeu de test avec les données brutes, le split déterministe et le scaler d’origine. Si cette vérification échoue, les courbes temporelles sont indisponibles et les montants restent en unités standardisées. Aucun horodatage calendaire n’est inventé.

Les filtres analytiques concernent uniquement **Fraud analytics**. Les métriques de performance restent calculées sur le jeu de test complet. Les routes `/analytics`, `/performance`, `/prediction` et `/explainability` sont directement accessibles ; les filtres ne sont pas encodés dans l’URL.

La configuration visuelle se trouve dans `.streamlit/config.toml` ; lancer Streamlit depuis la racine du dépôt pour la charger. Python 3.12 et Streamlit 1.57.0 ont servi à la vérification locale. Altair, déjà fourni avec Streamlit, est déclaré comme dépendance directe. L’identité éditoriale ivoire/cobalt du 9 décembre utilise une police locale sous licence OFL, une navigation claire et des couleurs sémantiques distinctes pour le volume et le risque. Le [rapport visuel et 4K](docs/visual-2026-12-09/README.md) décrit les contrôles de préservation et le workflow de capture.

```powershell
python -m unittest discover -s tests -v
```

Les tests requièrent les données et modèles locaux. Voir [l’audit et la vérification de Sentinel](docs/dashboard-qa.md), avec une capture desktop et une capture mobile dans `screenshots/`.

### API facultative

Pour lancer FastAPI en parallèle, ouvrir un deuxième terminal.

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload
```

Swagger est accessible sur [127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). `GET /health` indique si le modèle est chargé. `GET /model/info` décrit le modèle. `POST /predict` reçoit une liste numérique `features` déjà prétraitée, dans l’ordre des colonnes de `data/processed/X_test.csv`.

## Captures d’écran

La version finale de **Sentinel** est présentée ci-dessous : captures réelles de l’application Streamlit, puis mockups pour le portfolio. Cliquer sur une image pour ouvrir son fichier en pleine résolution.

### Captures natives 4K

Capturées avec un viewport de 1920 × 1080 et un DPR de 2, les images mesurent **3840 × 2160 pixels**, sans agrandissement artificiel.

**Executive overview — volumes, activité frauduleuse et indicateurs du modèle**

[![Sentinel — capture native 4K de la vue générale, avec navigation latérale et graphiques](screenshots/showcase-2026-12-09/sentinel-overview-4k.png)](screenshots/showcase-2026-12-09/sentinel-overview-4k.png)

**Model performance — métriques, courbes ROC et précision–rappel**

[![Sentinel — capture native 4K des performances du modèle](screenshots/showcase-2026-12-09/sentinel-performance-4k.png)](screenshots/showcase-2026-12-09/sentinel-performance-4k.png)

### Mockups du dashboard

Les mockups mesurent **4480 × 2520 pixels**. Le cadre est ajouté autour de la capture ; les pixels de l’interface sont conservés. Les aperçus WebP ci-dessous ouvrent les PNG complets.

[![Mockup Sentinel — vue générale du dashboard Streamlit](mockups/showcase-2026-12-09/sentinel-overview-preview.webp)](mockups/showcase-2026-12-09/sentinel-overview.png)

[![Mockup Sentinel — performances du modèle et courbes d’évaluation](mockups/showcase-2026-12-09/sentinel-performance-preview.webp)](mockups/showcase-2026-12-09/sentinel-performance.png)

Ces captures montrent le viewport, pas la totalité des pages : la matrice de confusion complète et le rapport détaillé se consultent en faisant défiler l’application. Le [manifeste de capture](screenshots/showcase-2026-12-09/capture-manifest.json) et le [rapport de validation visuelle](docs/visual-2026-12-09/README.md) documentent les dimensions, la provenance et les vérifications. Les captures temporaires de QA ne sont pas publiées ; les anciennes captures restent comme historique.

## Résultats

Exécution locale du 11 novembre 2026 sur le jeu de données Kaggle. Le pipeline a comparé les trois modèles sur 56 746 transactions de test, dont 95 fraudes.

- **Forêt aléatoire** · précision 54,68 %, rappel 80,00 %, F1 0,6496 et ROC-AUC 0,9806.
- **XGBoost** · précision 37,86 %, rappel 82,11 %, F1 0,5183 et ROC-AUC 0,9715.
- **Régression logistique** · précision 5,33 %, rappel 87,37 %, F1 0,1004 et ROC-AUC 0,9619.

La forêt aléatoire a détecté 76 fraudes, en a manqué 19 et a produit 63 fausses alertes. Ces mesures décrivent cette exécution. Le pipeline utilise le même jeu de test pour sélectionner le modèle et rapporter ses scores.

Le rapport d’évaluation et le graphique de cette exécution se trouvent localement dans `outputs/evaluation-results.txt` et `outputs/05_evaluation.png`.

## Auteur

Saad Sahraoui · [GitHub](https://github.com/saadshr) · [LinkedIn](https://linkedin.com/in/saadshr)
