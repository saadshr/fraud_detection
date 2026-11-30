"""Regression coverage for the existing API contract and Windows startup."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

import pandas as pd
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api import main


class ApiTests(unittest.TestCase):
    def test_windows_console_startup_keeps_model_loaded(self):
        env = dict(os.environ, PYTHONIOENCODING='cp1252')
        result = subprocess.run(
            [sys.executable, '-c', 'from api.main import model; assert model is not None'],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Model loaded', result.stdout)

    def test_health_and_model_info_contract(self):
        self.assertTrue(main.health_check()['model_loaded'])
        self.assertEqual(main.model_info()['features_expected'], main.model.n_features_in_)

    def test_prediction_matches_saved_model(self):
        row = pd.read_csv(ROOT / 'data/processed/X_test.csv', nrows=1)
        result = main.predict(main.Transaction(features=row.iloc[0].tolist()))
        self.assertEqual(result.is_fraud, bool(main.model.predict(row)[0]))
        self.assertEqual(result.fraud_probability, round(float(main.model.predict_proba(row)[0, 1]), 4))

    def test_incorrect_feature_count_is_rejected(self):
        with self.assertRaises(HTTPException) as caught:
            main.predict(main.Transaction(features=[1, 2]))
        self.assertEqual(caught.exception.status_code, 422)


if __name__ == '__main__':
    unittest.main()
