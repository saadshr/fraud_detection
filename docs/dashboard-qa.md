# Sentinel dashboard redesign — verification

Verified locally on 30 November 2026 with Python 3.12, Streamlit 1.57.0,
Altair 6.1.0, the repository's saved Random Forest, and local data artifacts.

## Scope and implementation

- `dashboard/app.py`: thin entry point, five URL-addressable pages, shared loading,
  resource error states, sidebar context, and provenance disclosure.
- `dashboard/data.py`: revision-aware caches, artifact validation, original model
  evaluation, raw-context reconciliation, input validation, and chart aggregates.
- `dashboard/charts.py`: consistent Altair charts, class-normalized histograms,
  ROC and precision–recall curves, and global feature importance.
- `dashboard/views.py`: executive overview, fraud analytics, model performance,
  transaction prediction, and model explainability.
- `dashboard/style.css`, `dashboard/logo.svg`, `dashboard/logo-mark.svg`, and
  `.streamlit/config.toml`: responsive layout, typography, navy/teal/coral color
  roles, desktop wordmark, and contrasting mobile icon.
- `requirements.txt`: Streamlit minimum 1.57; Altair declared directly. No package
  installation or additional visualization/ML dependency was required.
- `tests/test_dashboard.py`: artifact-backed regression checks.
- `README.md`: current navigation, operating instructions, and data semantics.

Training, feature engineering, preprocessing, model artifacts, scaler,
and prediction decision rules were preserved. The API response contract is
unchanged; only two console messages were made ASCII-safe. No model was trained
or saved.

## Reproduction

Run from the repository root with an interpreter containing the dependencies:

```powershell
python -m streamlit run dashboard/app.py --server.port 8501
python -m unittest discover -s tests -v
```

Use the interpreter in the environment containing the installed dependencies.
The verified environment used Streamlit 1.57.0 and scikit-learn 1.8.0.

## Automated verification

All **16 tests passed** in the release-audit run: 12 dashboard tests and 4 API
tests. The original nine dashboard tests were rerun before corrections and also
passed. Dashboard coverage includes:

1. Chart specifications validate.
2. Histogram counts reconcile to the test population; each class sums to 100%.
3. Incorrect feature counts, nonnumeric values, NaN, and infinity are rejected.
4. Metrics reconcile with confusion-matrix counts and the saved evaluation.
5. Missing optional raw context produces an explicit unavailable state.
6. Precision–recall curves retain both endpoints.
7. Example and manual predictions match the saved model; floating scores use
   a numerical tolerance because parallel forest reduction can vary at ~1e-16.
8. Every raw feature and label reconciles with the saved test data; hourly
   totals reconcile; a simulated mismatch withholds raw amount/time context.
9. Single-class selections have no ROC-AUC; absent fraud has zero recall.
10. Unreadable model artifacts produce an actionable validation error.
11. Streamlit AppTest verifies missing and corrupt model states without an
    uncaught application exception.
12. A real empty optional scaler file withholds raw context gracefully.

API regression tests cover Windows `cp1252` startup, health/model-info responses,
prediction parity, and rejection of incorrect feature counts. A separate HTTP
smoke check through FastAPI TestClient returned 200 for `/health`, `/model/info`,
and a valid `/predict` request, and 422 for an invalid feature count. The
TestClient smoke check was run with the existing installed tooling; no new test
dependency was introduced.

Measured full-test results: 56,746 transactions, 95 actual frauds, 76 true
positives, 19 false negatives, 63 false positives, and 56,588 true negatives.
Precision 54.68%, recall 80.00%, F1 0.6496, ROC-AUC 0.9806. These values are
computed at runtime, not embedded as dashboard data.

## Playwright MCP verification

Inspected the actual running app at 1440 × 1100 and 390 × 844:

- Visited all five pages; no Streamlit application exceptions were observed.
- Class filters returned 95 frauds and 56,651 legitimate transactions.
- Combined decision filters returned 19 missed frauds, 63 false alerts,
  and 139 total alerts; reset returned all 56,746 transactions.
- Exercised fraud count, fraud rate, and transaction volume trend modes;
  changed the feature selector and verified the chart update.
- Rendered ROC, precision–recall, confusion matrix, classification report,
  transaction table, and feature importance.
- Downloaded the filtered transaction CSV and feature-importance CSV.
  The release audit also fetched the actual CSV responses and verified 19
  missed-fraud rows and all 30 feature-importance rows.
- Legitimate example: 1.24% fraud score, classified as legitimate.
- Fraud example: 99.95% fraud score, flagged for review.
- Valid manual example reproduced the legitimate result. Short input and
  NaN input produced validation messages. Changing the input source cleared
  the previous assessment.
- Exercised the importance slider by keyboard and opened the detailed values.
- Opened mobile navigation and ran the fraud example successfully.
- Confirmed no document-wide horizontal overflow on mobile overview or
  prediction. Tables retain native horizontal scrolling as needed.
- Inspected screenshots and corrected series marker colors, histogram
  overlay behavior, ROC merged axis titles, precision–recall endpoint retention,
  feature-label space, and the mobile logo's contrast.

Two browser-chrome-free viewport captures are retained for publication:

- `screenshots/redesign-overview.png`
- `screenshots/redesign-mobile-overview.png`

Redundant local captures and obsolete screenshots with personal browser chrome
are excluded from Git; the local files are preserved.

## Release-audit corrections and integrity

- Fast-forwarded to the existing published `main` history, preserving the remote
  README wording update and its merge commit. No published history was rewritten.
- An empty optional scaler previously raised `EOFError` and prevented the app
  from loading. It now produces an unavailable-context message while model
  evaluation remains available. Unreadable model files receive a clear error.
- Emoji console messages could raise `UnicodeEncodeError` during API startup on
  Windows and incorrectly enter the model-load failure handler. ASCII-safe
  messages fix this without changing any endpoint schema, decision, or threshold.
- SHA-256 fingerprints of the model, scaler, `X_test.csv`, and `y_test.csv` were
  recorded before verification and checked again before publication. Pipeline
  scripts under `src/` remain unchanged against the published baseline.
- Publication excludes datasets, models, credentials, environments, caches,
  logs, and local browser-test output. Text files were checked for common token,
  private-key, and absolute Windows user-path patterns; no matches were found.

## Remaining limitations

- This is a historical local evaluation, not a live transaction feed.
- The original pipeline selects the winning model using the test set and fits
  the initial Amount/Time scalers before splitting. The app discloses this;
  independent validation and calibration remain future ML work.
- SHAP is not installed in the verified environment. Native impurity-based
  feature importance is available. The optional SHAP branch was not exercised.
- Manual prediction requires the original preprocessed feature format. The
  initial Amount/Time scalers were not saved separately, so a new raw-input
  production preprocessing pipeline was intentionally not introduced.
- Analytics filters are session widgets on their own page; routes are
  shareable, but filter selections are not encoded in the URL.
- Streamlit emitted transient Vega initialization warnings during early chart
  testing and recovered from nested-route health/host-config probes returning
  404 after a reload. Charts, navigation, calculations, and exports rendered
  successfully; these were not application exceptions.
- Existing layout CSS uses Streamlit data-testid attributes; review visual
  behavior when upgrading Streamlit. The verified version is 1.57.0.
