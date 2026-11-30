"""Streamlit entry point. Run from the repository root."""
from pathlib import Path
import streamlit as st
from data import MODEL_PATH, X_TEST_PATH, Y_TEST_PATH, evaluate, load_model, load_context
from views import overview, analytics, performance, prediction, explainability

HERE = Path(__file__).resolve().parent
st.set_page_config(page_title="Sentinel | Fraud intelligence", page_icon=":material/security:", layout="wide")
st.html(f"<style>{HERE.joinpath('style.css').read_text(encoding='utf-8')}</style>")
st.logo(str(HERE / "logo.svg"), icon_image=str(HERE / "logo-mark.svg"), size="large")
if not all(path.is_file() for path in (MODEL_PATH, X_TEST_PATH, Y_TEST_PATH)):
    st.error("Model or test data unavailable. Follow the preparation and training steps in README.md.")
    st.stop()
try:
    revision = MODEL_PATH.stat().st_mtime_ns
    data_revision = (X_TEST_PATH.stat().st_mtime_ns, Y_TEST_PATH.stat().st_mtime_ns)
    with st.spinner("Verifying model and transaction data…"):
        model = load_model(revision)
        X, y, predicted, scores = evaluate(revision, data_revision)
        context, context_note = load_context(data_revision)
except (ValueError, OSError, ImportError) as error:
    st.error(f"Unable to load the local evaluation: {error}")
    st.caption("Restore compatible model and data artifacts using the existing pipeline. No fallback metrics are shown.")
    st.stop()
bundle = dict(model=model, X=X, y=y, predicted=predicted, scores=scores, context=context, context_note=context_note)

def render(view):
    def page():
        st.markdown('<div class="workspace-bar">INTELLIGENCE WORKSPACE <span>LOCAL EVALUATION · SAVED MODEL</span></div>', unsafe_allow_html=True)
        view(**bundle)
        with st.expander("Data provenance & evaluation limitations", icon=":material/database:"):
            st.markdown("All model metrics are computed from `models/fraud_model.pkl`, `data/processed/X_test.csv` and `y_test.csv`. Analytics use these same test rows. This is a historical evaluation, with no live transaction feed.")
            st.write(context_note)
            st.markdown("The existing pipeline uses the test set for model selection and final reporting. It also fits the initial Amount/Time scaling before the split. Scores require independent validation before production use. SMOTE is applied only to the training split; it is not part of the displayed transaction population.")
            st.caption("Artifact modification times identify local files, not transaction dates. V1–V28 are anonymized PCA features; business meanings are unavailable.")
        st.markdown('<div class="page-footer">SENTINEL / FRAUD INTELLIGENCE <span>Historical test set · Model decisions preserved</span></div>', unsafe_allow_html=True)
    return page

pages = [
    st.Page(render(overview), title="Executive overview", icon=":material/space_dashboard:", default=True),
    st.Page(render(analytics), title="Fraud analytics", icon=":material/query_stats:", url_path="analytics"),
    st.Page(render(performance), title="Model performance", icon=":material/model_training:", url_path="performance"),
    st.Page(render(prediction), title="Transaction prediction", icon=":material/troubleshoot:", url_path="prediction"),
    st.Page(render(explainability), title="Model explainability", icon=":material/account_tree:", url_path="explainability"),
]
nav = st.navigation({"WORKSPACE": pages})
with st.sidebar:
    st.markdown("<div class='sidebar-label'>EVALUATION ENVIRONMENT</div>", unsafe_allow_html=True)
    st.badge("Model loaded", icon=":material/check_circle:", color="green")
    st.markdown(f"**{type(model).__name__.replace('Classifier', '')}**")
    st.caption(f"{model.n_features_in_} input features · {len(y):,} test rows")
    st.caption("Saved model · Original decision rule")
    st.page_link(pages[3], label="Analyze a transaction", icon=":material/arrow_forward:")
    st.markdown("<div class='sidebar-label'>PROJECT</div>", unsafe_allow_html=True)
    st.caption("Credit card fraud detection\n\nSaad Sahraoui · ENSAM Rabat")
    st.link_button("Repository & documentation", "https://github.com/saadshr/fraud_detection", icon=":material/code:")
nav.run()
