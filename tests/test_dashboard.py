"""Run: python -m unittest discover -s tests -v (uses local saved artifacts)."""
import sys
import unittest
import pickle
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
import data
import charts

class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.revision = data.MODEL_PATH.stat().st_mtime_ns
        cls.data_revision = (data.X_TEST_PATH.stat().st_mtime_ns, data.Y_TEST_PATH.stat().st_mtime_ns)
        cls.model = data.load_model(cls.revision)
        cls.X, cls.y, cls.predicted, cls.scores = data.evaluate(cls.revision, cls.data_revision)

    def test_predictions_preserve_saved_model(self):
        for label in (0, 1):
            row = self.X.loc[self.y == label].iloc[[0]]
            decision, score = data.predict_transaction(self.model, row)
            self.assertEqual(decision, int(self.model.predict(row)[0]))
            self.assertAlmostEqual(score, self.model.predict_proba(row)[0, 1])
            parsed = data.parse_transaction(", ".join(map(str, row.iloc[0])), self.X.columns)
            parsed_decision, parsed_score = data.predict_transaction(self.model, parsed)
            self.assertEqual(parsed_decision, decision)
            self.assertAlmostEqual(parsed_score, score, places=12)

    def test_metric_reconciliation(self):
        m = data.metrics(self.y, self.predicted, self.scores)
        self.assertEqual(m['total'], m['tn'] + m['fp'] + m['fn'] + m['tp'])
        self.assertEqual(m['fraud'], m['tp'] + m['fn'])
        self.assertAlmostEqual(m['precision'], m['tp'] / m['alerts'])
        self.assertAlmostEqual(m['recall'], m['tp'] / m['fraud'])
        # Reconcile with the repository's saved evaluation, without baking it into UI.
        self.assertEqual((m['tn'], m['fp'], m['fn'], m['tp']), (56588, 63, 19, 76))
        self.assertAlmostEqual(m['auc'], .9806, places=4)

    def test_manual_input_validation(self):
        for text in ("", "one, two", "1,2", ",".join(["nan"] * 30), ",".join(["inf"] * 30)):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    data.parse_transaction(text, self.X.columns)

    def test_raw_context_and_hourly_totals(self):
        context, note = data.load_context(self.data_revision)
        self.assertIsNotNone(context, note)
        self.assertEqual(len(context), len(self.X))
        self.assertTrue(context['Amount'].ge(0).all())
        frame = data.transaction_frame(self.X, self.y, self.predicted, self.scores, context)
        hourly = data.hourly_summary(frame)
        self.assertEqual(hourly['Transactions'].sum(), len(self.X))
        self.assertEqual(hourly['Fraud'].sum(), int(self.y.sum()))
        # A modified raw/scaler pair must never attach incorrect time or amount.
        with patch.object(data.np, 'allclose', return_value=False):
            context, note = data._load_context.__wrapped__(self.data_revision, 1, 1)
            self.assertIsNone(context)
            self.assertIn('could not be reconciled', note)

    def test_missing_raw_context(self):
        context, note = data._load_context.__wrapped__(self.data_revision, None, None)
        self.assertIsNone(context)
        self.assertIn('unavailable', note)

    def test_unreadable_model_has_actionable_error(self):
        for error in (EOFError(), pickle.UnpicklingError('invalid pickle'), KeyError(0)):
            with self.subTest(error=type(error).__name__), patch.object(data.joblib, 'load', side_effect=error):
                with self.assertRaisesRegex(ValueError, 'saved model artifact could not be read'):
                    data.load_model.__wrapped__(0)

    def test_app_reports_missing_or_corrupt_model_without_exception(self):
        from streamlit.testing.v1 import AppTest
        with tempfile.TemporaryDirectory() as folder:
            broken = Path(folder) / 'model.pkl'
            for exists in (False, True):
                if exists:
                    broken.write_bytes(b'')
                with self.subTest(exists=exists), patch.object(data, 'MODEL_PATH', broken):
                    app = AppTest.from_file(str(data.ROOT / 'dashboard/app.py')).run(timeout=60)
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(len(app.error), 1)
                self.assertIn('saved model artifact' if exists else 'Model or test data unavailable', app.error[0].value)

    def test_corrupt_optional_scaler_keeps_context_unavailable(self):
        with tempfile.TemporaryDirectory() as folder:
            broken = Path(folder) / 'scaler.pkl'
            broken.write_bytes(b'')
            with patch.object(data, 'SCALER_PATH', broken):
                context, note = data._load_context.__wrapped__(self.data_revision, 1, 1)
        self.assertIsNone(context)
        self.assertIn('EOFError', note)

    def test_histogram_counts_and_normalization(self):
        labels = np.where(self.y == 1, 'Fraud', 'Legitimate')
        hist = data.histogram(self.X['V14'], labels)
        self.assertEqual(hist['Count'].sum(), len(self.X))
        for label in ('Fraud', 'Legitimate'):
            self.assertAlmostEqual(hist.loc[hist['Class'] == label, 'Share'].sum(), 1)

    def test_chart_specs_validate(self):
        labels = np.where(self.y == 1, 'Fraud', 'Legitimate')
        hist = data.histogram(self.X['V14'], labels)
        for chart in (charts.roc(self.y, self.scores), charts.pr(self.y, self.scores), charts.distribution(hist, 'V14')):
            self.assertIsInstance(chart.to_dict(), dict)

    def test_pr_curve_preserves_endpoints(self):
        spec = charts.pr(self.y, self.scores).to_dict()
        records = spec['data']['values']
        self.assertEqual(records[0]['Recall'], 1)
        self.assertEqual(records[-1]['Recall'], 0)
        self.assertEqual(records[-1]['Precision'], 1)

    def test_single_class_filter_has_no_auc(self):
        selected = self.y == 0
        m = data.metrics(self.y[selected], self.predicted[selected], self.scores[selected])
        self.assertIsNone(m['auc'])
        self.assertEqual(m['fraud'], 0)
        self.assertEqual(m['recall'], 0)

if __name__ == '__main__':
    unittest.main()
