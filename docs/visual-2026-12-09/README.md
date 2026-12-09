# Sentinel — identité éditoriale et visuels 4K

9 décembre 2026. Refonte de présentation uniquement, sur `main`.

## Direction et périmètre

Le public et le parcours restent identiques : analyser le jeu de test historique,
comprendre le compromis entre rappel et fausses alertes, puis inspecter une
transaction prétraitée. Les cinq pages, leurs textes métier, les filtres locaux,
les exports et les avertissements d’évaluation sont conservés.

L’interface prend une direction fintech éditoriale : ivoire `#F7F6F2`, surfaces
blanches, graphite `#242936`, cobalt `#344DD2` pour les actions et les séries
normales, brique `#B34437` pour le risque. La navigation claire, le bandeau de
chiffres ouvert et les titres Space Grotesk la distinguent du hero sombre, de la
sidebar verte et des cartes industrielles de MachineGuard. Ce dernier n’a pas
été modifié.

La police est servie localement depuis `dashboard/static/fonts/`, avec sa licence
OFL. Les widgets restent natifs ; aucune migration, installation ou nouvelle
dépendance d’exécution n’a été nécessaire. Altair conserve les mêmes données,
agrégations, échelles et unités ; seuls les couleurs et attributs de présentation
changent. Le nombre d’instances et les tableaux bornés sont inchangés.

Les skills utilisés sont developing-with-streamlit, streamlit-dashboard-quality,
frontend-design-intelligence, build-dashboard, data-visualization et
high-resolution-showcase. Les références Streamlit proviennent de la version
installée 1.57.0. La recherche DesignSystem « editorial fintech fraud intelligence
warm white cobalt analytics » utilise le catalogue figé au commit
`9b553f6f9ae69c4fa6d9cbeccc97f96d4c229d87`. Ses recommandations de contraste et de
densité ont servi de repères ; le modèle marketing, les appels commerciaux et
les imports de polices externes ont été écartés.

## Préservation et tests

- 18 tests Python passent, dont les 16 tests existants.
- `protected-artifacts.json` enregistre les empreintes de 14 fichiers : pipeline,
  module de données, API, modèles, scaler et CSV traités. Tous sont inchangés.
- Un test compare les enregistrements des cinq familles de graphiques à la version
  publiée `d2f577b`. Les données des courbes et distributions sont identiques.
- Playwright vérifie les cinq pages à 1440, 1920, 768, 390 et 320 px : 25 états de
  page, police locale chargée, absence de débordement global et métadonnées non
  masquées par l’en-tête natif.
- Les filtres retrouvent 95 fraudes et 19 fraudes manquées ; le CSV contient bien
  les 19 lignes correspondantes. L’export d’importance contient 30 variables.
- Exemples légitime/fraude et saisie manuelle : scores inchangés de 1,24 %, 99,95 %
  et 1,24 %. La saisie invalide est rejetée. Slider au clavier, navigation mobile,
  état SHAP indisponible et rapport de classification vérifiés.
- Les cinq couples de couleurs contrôlés dépassent 4,5:1 ; détails dans
  `contrast-samples.json`. Ces échantillons ne constituent pas une certification
  d’accessibilité ni une vérification de tous les lecteurs d’écran.

`browser-results.json` contient les résultats réels. La session MCP partagée étant
occupée, les tests ont utilisé Playwright déjà installé et Edge headless isolé
158.0.4370.61. Aucun navigateur utilisateur n’a été fermé. Les erreurs transitoires
de sondes Streamlit sur les routes secondaires sont conservées dans le rapport ;
aucune exception applicative n’a été observée. Les captures temporaires de QA
restent hors du dépôt.

## Captures et mockups

Deux captures réelles : `screenshots/showcase-2026-12-09/`.

- `sentinel-overview-4k.png` : vue générale et indicateurs du jeu de test.
- `sentinel-performance-4k.png` : métriques et courbes ROC/précision-rappel.
- Viewport 1920 × 1080 CSS, DPR mesuré 2, PNG natif 3840 × 2160.
- Le manifeste conserve les empreintes, sélecteurs de préparation, version du
  navigateur, dimensions et date de capture. Données, graphiques, tableaux,
  polices et géométrie sont attendus avant la prise de vue.

`mockups/showcase-2026-12-09/` contient les deux cadres PNG 4480 × 2520, les JSON
de provenance et deux aperçus WebP 1920 × 1080 d’environ 86 Ko. Le helper de
high-resolution-showcase a été réutilisé : aucune reconstruction générative,
déformation, accentuation ou mise à l’échelle supérieure à 1. Le cadre est léger,
avec fond neutre et ombre extérieure. Ses assertions vérifient les pixels
intérieurs et l’intégrité des originaux.

Les images montrent le viewport, pas toute la page : le rapport détaillé et la
fin de la matrice de confusion se consultent en défilant. À la taille d’une carte
mobile, ces vues générales donnent la composition ; les PNG plein format sont
disponibles pour lire les détails. Le portfolio utilise la vue générale sur la
carte et la vue des performances dans le dossier.

## Reproduction

Utiliser les chemins des outils réellement installés. Ne pas installer ou
télécharger un navigateur implicitement. Le dossier de sortie doit être neuf.

```powershell
python -m streamlit run dashboard/app.py --server.port 8511
python -m unittest discover -s tests -v
# capture.cjs et frame.py proviennent du skill high-resolution-showcase existant.
node $CaptureHelper $NodeModules $BrowserExe scripts/capture-showcase.json screenshots/NOUVEAU_RUN
python scripts/build_showcase.py $FrameHelper screenshots/NOUVEAU_RUN mockups/NOUVEAU_RUN
node scripts/verify_visual.cjs $NodeModules $BrowserExe http://127.0.0.1:8511 docs/visual-2026-12-09/browser-results.json $TemporaryEvidence
```

Les limitations ML restent celles documentées : données historiques, sélection
du modèle sur le jeu de test, normalisation initiale avant split, scores non
calibrés et SHAP absent. Aucun modèle ni seuil n’a été modifié.
