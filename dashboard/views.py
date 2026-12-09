"""Five focused views; shared metrics and chart definitions live in adjacent modules."""
import importlib.util
from html import escape

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import classification_report, average_precision_score

import charts
from data import metrics, transaction_frame, hourly_summary, histogram, parse_transaction, predict_transaction

def heading(kicker, title, description):
    st.markdown(f'<div class="eyebrow">{escape(kicker)}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="intro">{escape(description)}</div>', unsafe_allow_html=True)

def insight(text):
    st.markdown(f'<div class="insight">{text}</div>', unsafe_allow_html=True)

def summary(m):
    rate = m['fraud'] / m['total'] if m['total'] else 0
    st.markdown(f'''<div class="summary-grid">
    <div class="summary-stat"><span class="label">Transactions analyzed</span><strong>{m['total']:,}</strong><small>Historical test population</small></div>
    <div class="summary-stat alert"><span class="label">Confirmed fraudulent transactions</span><strong>{m['fraud']:,}</strong><small>{rate:.3%} of analyzed transactions</small></div>
    <div class="summary-stat"><span class="label">Fraud detection rate · Recall</span><strong>{m['recall']:.1%}</strong><small>{m['tp']:,} of {m['fraud']:,} actual frauds detected</small></div>
    </div>''', unsafe_allow_html=True)

def model_strip(m):
    with st.container(border=True, key="sentinel_quality"):
        st.subheader("Model quality at a glance")
        cols = st.columns(4)
        for col, label, value, help_text in zip(cols,
                ["Precision", "Recall", "F1 score", "ROC-AUC"],
                [f"{m['precision']:.2%}", f"{m['recall']:.2%}", f"{m['f1']:.4f}", f"{m['auc']:.4f}" if m['auc'] is not None else "Unavailable"],
                ["True frauds / all model alerts", "Detected frauds / all actual frauds", "Harmonic mean of precision and recall", "Ranking performance across thresholds"]):
            col.metric(label, value, help=help_text)

def mix(m):
    legit = m['total'] - m['fraud']
    st.subheader("Transaction composition")
    st.caption("Actual labels · full test set")
    st.markdown(f'''<div class="mix-row"><span>Legitimate</span><b>{legit:,} · {legit/m['total']:.3%}</b></div>
    <div class="mix-row"><span>Fraudulent</span><b>{m['fraud']:,} · {m['fraud']/m['total']:.3%}</b></div>
    <div class="mix-line" role="img" aria-label="Legitimate share {legit/m['total']:.3%}"><span style="width:{legit/m['total']*100}%"></span></div>''', unsafe_allow_html=True)
    st.caption("Fraud is rare. Read alert precision alongside recall; overall accuracy can hide missed fraud.")

def overview(model, X, y, predicted, scores, context, **_):
    heading("PORTFOLIO INTELLIGENCE", "A clearer view of transaction risk.", "Monitor fraud exposure, understand model tradeoffs, and investigate individual predictions.")
    m = metrics(y, predicted, scores)
    summary(m)
    left, right = st.columns([2.1, 1], gap="medium")
    with left.container(border=True, key="sentinel_activity"):
        st.subheader("Fraud activity across the observation window")
        if context is not None:
            frame = transaction_frame(X, y, predicted, scores, context)
            charts.show(charts.trend(hourly_summary(frame)), key="overview_trend", height=260)
            st.caption("Actual fraudulent test transactions · 2-hour bins · elapsed time, not calendar dates")
        else:
            st.info("Hourly activity is unavailable because raw transaction time could not be verified.")
            st.caption("Model metrics below still use the complete saved test set.")
    with right.container(border=True, key="sentinel_composition"):
        mix(m)
        st.metric("Model alerts", f"{m['alerts']:,}", help="All test transactions classified as fraud")
    insight(f"<b>{m['tp']} frauds detected. {m['fn']} missed.</b> Of {m['alerts']} alerts, {m['fp']} were legitimate transactions. Precision of {m['precision']:.1%} describes the resulting review workload.")
    model_strip(m)
    st.caption(f"{type(model).__name__} · {X.shape[1]} preprocessed features · full test set · no decision threshold changes")

def analytics(model, X, y, predicted, scores, context, **_):
    heading("PATTERNS & EXPOSURE", "Fraud analytics", "Explore transaction patterns using actual labels and the saved model’s predictions.")
    frame = transaction_frame(X, y, predicted, scores, context)
    with st.container(border=True):
        a, b = st.columns(2)
        actual = a.segmented_control("Actual transaction class", ["All", "Legitimate", "Fraud"], default="All", key="analytics_class")
        result = b.selectbox("Model decision", ["All decisions", "Flagged", "Legitimate"], key="analytics_decision")
        selected = frame.copy()
        if actual and actual != "All":
            selected = selected.loc[selected["Actual"] == actual]
        if result != "All decisions":
            selected = selected.loc[selected["Prediction"] == result]
        st.caption("Filters apply to all charts, metrics, table, and export on this page. Model performance uses the full test set.")
    if selected.empty:
        st.info("No transactions match these filters. Select All classes or All decisions to broaden the view.")
        return
    filtered = metrics(y.iloc[selected.index], predicted[selected.index], scores[selected.index])
    cols = st.columns(3)
    cols[0].metric("Transactions in view", f"{len(selected):,}")
    cols[1].metric("Actual frauds in view", f"{filtered['fraud']:,}")
    cols[2].metric("Fraud share in view", f"{filtered['fraud']/len(selected):.3%}")
    a, b = st.columns([1.2, 1], gap="medium")
    with a.container(border=True):
        st.subheader("Fraud movement")
        if context is not None:
            measure = st.segmented_control("Trend measure", ["Fraud", "Fraud rate", "Transactions"], default="Fraud", key="trend_measure") or "Fraud"
            charts.show(charts.trend(hourly_summary(selected), measure, charts.TEAL if measure == "Transactions" else charts.CORAL), key="analytics_trend")
            st.caption("2-hour bins · fraud rate = actual frauds / transactions in each bin · partial edge bins possible")
        else:
            st.info("Verified raw time is unavailable. No inferred timeline is shown.")
    with b.container(border=True):
        st.subheader("Transaction amount distribution")
        if context is not None:
            values = np.log1p(selected["Amount"])
            axis = "Transaction amount · ln(1 + EUR)"
        else:
            values = X.loc[selected.index, "Amount_scaled"]
            axis = "Amount · model-standardized units"
        charts.show(charts.distribution(histogram(values, selected["Actual"]), axis), key="amount_distribution")
        st.caption("Each class is normalized separately; all amounts, including zero, are retained.")
    with st.container(border=True):
        st.subheader("Feature distribution by actual class")
        options = list(X.columns)
        feature = st.selectbox("Feature to inspect", options, index=options.index("V14"), key="analytics_feature")
        charts.show(charts.distribution(histogram(X.loc[selected.index, feature], selected["Actual"]), f"{feature} · model-standardized units"), key="feature_distribution", height=220)
        st.caption("Shared bin edges; class-normalized shares. Anonymized features reveal statistical differences, not business causes.")
    with st.container(border=True):
        st.subheader("Transaction explorer")
        display = selected.sort_values("Fraud score", ascending=False)
        st.caption(f"{len(display):,} matching rows · highest model score first · first 200 shown · test row IDs are zero-based")
        st.dataframe(display.head(200), hide_index=True, column_config={
            "Fraud score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="percent"),
            "Amount": st.column_config.NumberColumn("Amount (EUR)", format="€%.2f"),
            "Hour": st.column_config.NumberColumn("Elapsed hour", format="%.2f")})
        st.download_button("Export filtered transactions", display.to_csv(index=False), "sentinel_transactions.csv", "text/csv", icon=":material/download:")

def performance(model, X, y, predicted, scores, **_):
    heading("VALIDATION & TRADEOFFS", "Model performance", "Measured performance of the saved model on the complete historical test set.")
    m = metrics(y, predicted, scores)
    model_strip(m)
    a, b = st.columns(2, gap="medium")
    with a.container(border=True):
        st.subheader("ROC curve")
        st.caption(f"ROC-AUC {m['auc']:.4f} · dashed diagonal = random ranking")
        charts.show(charts.roc(y, scores), key="roc_curve", height=260)
    with b.container(border=True):
        st.subheader("Precision–recall curve")
        st.caption(f"Average precision {average_precision_score(y, scores):.4f} · fraud prevalence {m['fraud']/m['total']:.3%}")
        charts.show(charts.pr(y, scores), key="pr_curve", height=260)
    a, b = st.columns([1.1, 1], gap="medium")
    with a.container(border=True):
        st.subheader("Confusion matrix")
        st.caption("Counts at the saved model’s original decision rule")
        st.markdown(f'''<table class="fraud-matrix" aria-label="Confusion matrix"><thead><tr><th scope="col">Actual ↓ / Predicted →</th><th scope="col">Legitimate</th><th scope="col">Fraud</th></tr></thead><tbody>
        <tr><th scope="row">Legitimate</th><td><strong>{m['tn']:,}</strong>True negatives</td><td class="bad"><strong>{m['fp']:,}</strong>False alerts</td></tr>
        <tr><th scope="row">Fraud</th><td class="bad"><strong>{m['fn']:,}</strong>Missed frauds</td><td><strong>{m['tp']:,}</strong>Detected frauds</td></tr></tbody></table>''', unsafe_allow_html=True)
    with b.container(border=True):
        st.subheader("What the scores mean")
        st.markdown(f"**{m['tp']} of {m['fraud']} frauds detected.** Recall measures how much fraud the model catches.")
        st.markdown(f"**{m['fp']} false alerts among {m['alerts']} alerts.** Precision measures how many alerts are actual fraud.")
        st.markdown("**ROC-AUC evaluates ranking across thresholds.** It can remain high despite substantial false alerts when fraud is rare. The precision–recall curve adds context for this imbalance.")
        st.caption("Curves explore thresholds; they do not modify the model decision rule.")
    with st.container(border=True):
        st.subheader("Classification report")
        report = classification_report(y, predicted, target_names=["Legitimate", "Fraud"], output_dict=True, zero_division=0)
        table = pd.DataFrame({k: v for k, v in report.items() if isinstance(v, dict)}).T
        table.index.name = "Class / average"
        table["support"] = table["support"].astype(int)
        st.dataframe(table, column_config={c: st.column_config.NumberColumn(c.capitalize(), format="%.4f") for c in ["precision", "recall", "f1-score"]})
        st.caption(f"Accuracy: {report['accuracy']:.4%}. Weighted averages are dominated by legitimate transactions; inspect the fraud row.")
    insight("<b>Evaluation scope:</b> this test set was also used to select the winning model. These are retrospective project results, not independent production validation.")

def prediction(model, X, y, predicted, scores, context, **_):
    heading("TRANSACTION INVESTIGATION", "Inspect a transaction.", "Analyze a verified test example or supply features in the saved model’s expected format.")
    choice = st.segmented_control("Input source", ["Legitimate example", "Fraud example", "Manual input"], default="Legitimate example", key="input_source") or "Legitimate example"
    actual = {"Legitimate example": 0, "Fraud example": 1}.get(choice)
    a, b = st.columns([1.2, 1], gap="medium")
    transaction, row_id = None, None
    with a.container(border=True, key="sentinel_inputs"):
        st.subheader("01 / Transaction inputs")
        if actual is not None:
            candidates = X.index[y == actual].tolist()
            row_id = st.selectbox("Test transaction", candidates, format_func=lambda v: f"Test row {v:,}", key=f"example_{actual}")
            transaction = X.loc[[row_id]]
            if context is not None:
                ca, cb = st.columns(2)
                ca.metric("Transaction amount", f"€{context.loc[row_id, 'Amount']:,.2f}")
                cb.metric("Elapsed hour", f"{context.loc[row_id, 'Hour']:.2f}")
            st.caption("Unmodified test features. The actual label is shown alongside the result after analysis.")
        with st.form("transaction", border=False):
            raw = None
            if actual is None:
                st.caption(f"Enter {X.shape[1]} model-ready values. Amount and time must already be preprocessed; raw euro values cannot be submitted directly.")
                raw = st.text_area(f"Preprocessed features ({X.shape[1]} values)", placeholder="0.12, -1.43, 0.08, …", height=150)
            submitted = st.form_submit_button("Analyze transaction", type="primary", icon=":material/search:", width="stretch")
        with st.expander("Feature order & example values"):
            st.caption("Copy a row from data/processed/X_test.csv without its header. No card numbers or personal information.")
            st.code(", ".join(X.columns), language=None, wrap_lines=True)
            st.code(", ".join(str(v) for v in X.iloc[0]), language=None, wrap_lines=True)
        if transaction is not None:
            with st.expander("Inspect all preprocessed inputs"):
                st.dataframe(transaction.T.rename(columns={row_id: "Value"}))
    # Results are scoped to current inputs; rerunning after a selection change removes stale results.
    with b.container(border=True, key="sentinel_assessment"):
        st.subheader("02 / Model assessment")
        if not submitted:
            st.markdown("### Ready for analysis")
            st.write("Select a transaction and run the model to see its fraud probability and decision.")
            st.caption("Inference uses the saved classifier directly. Inputs are never rescaled a second time.")
        else:
            try:
                if actual is None:
                    transaction = parse_transaction(raw, X.columns)
                decision, score = predict_transaction(model, transaction)
            except ValueError as error:
                st.error(str(error))
            else:
                label = "Flagged for review" if decision else "Classified as legitimate"
                st.markdown(f'''<div class="status-result {'flagged' if decision else ''}"><div class="eyebrow">MODEL PREDICTION</div><h2>{label}</h2><div class="probability">{score:.2%}</div><div>Estimated fraud probability</div></div>''', unsafe_allow_html=True)
                st.progress(min(1., max(0., score)))
                if actual is not None:
                    st.markdown(f"**Actual label:** {'Fraud' if actual else 'Legitimate'} · **{'Correct prediction' if decision == actual else 'Model error'}**")
                st.markdown("The decision comes from `model.predict()`; the probability is the model’s estimated fraud-class score. It is not a confirmed fraud finding or a calibrated real-world likelihood.")
                st.caption("Training uses SMOTE and class weighting. This can affect probability calibration. The dashboard preserves the original decision rule.")

def explainability(model, X, y, predicted, scores, **_):
    heading("MODEL TRANSPARENCY", "Understand the signals.", "Explore the features the saved model uses most, with clear limits on interpretation.")
    if not hasattr(model, "feature_importances_"):
        st.info("Native feature importance is unavailable for this saved model type.")
        return
    frame = pd.DataFrame({"Feature": X.columns, "Importance": model.feature_importances_}).sort_values("Importance", ascending=False)
    top = frame.head(3)
    insight(f"<b>{', '.join(escape(v) for v in top['Feature'])}</b> account for <b>{top['Importance'].sum():.1%}</b> of total native feature importance. These are global model signals, not causes of fraud.")
    a, b = st.columns([1.5, 1], gap="medium")
    with a.container(border=True):
        st.subheader("Global feature importance")
        count = st.slider("Features to display", 5, len(frame), 12, key="importance_count")
        charts.show(charts.importance(frame.head(count)), key="feature_importance", height=max(290, count * 24))
        st.caption("Mean decrease in impurity · importance sums to 100% across all model features")
    with b.container(border=True):
        st.subheader("How to read this view")
        st.markdown("**Longer bars indicate greater influence** on the forest’s training splits. They do not indicate whether a feature raises or lowers an individual transaction’s fraud score.")
        st.markdown("**V1–V28 are anonymized PCA features.** Their original business meanings cannot be recovered from this dataset.")
        st.markdown("**Importance is not causality.** Correlated features may share influence, and impurity importance can favor features with many split points.")
        if importlib.util.find_spec("shap") is None:
            st.caption("SHAP is not installed in this environment. Native feature importance is shown; no local attribution is inferred.")
        else:
            st.caption("SHAP is available. Generate a bounded local explanation below.")
            if st.button("Explain the first fraud example with SHAP"):
                import shap
                row = X.loc[y == 1].iloc[[0]]
                with st.spinner("Computing SHAP attribution…"):
                    explanation = shap.TreeExplainer(model)(row, check_additivity=False)
                values = np.asarray(explanation.values)
                if values.ndim == 3:
                    values = values[:, :, list(model.classes_).index(1)]
                local = pd.DataFrame({"Feature": X.columns, "SHAP contribution": values[0]})
                st.dataframe(local.reindex(local["SHAP contribution"].abs().sort_values(ascending=False).index), hide_index=True)
                st.caption("Positive contributions raise the model output relative to its expected value; units depend on the explainer’s model output. One test transaction, not a global ranking.")
    with st.expander("All feature importance values"):
        st.dataframe(frame, hide_index=True, column_config={"Importance": st.column_config.NumberColumn(format="percent")})
        st.download_button("Export feature importance", frame.to_csv(index=False), "sentinel_feature_importance.csv", "text/csv", icon=":material/download:")
