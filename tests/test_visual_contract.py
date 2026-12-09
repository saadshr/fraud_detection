"""The visual refresh must not modify business artifacts or chart data."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'dashboard'))
import charts

class VisualPreservationTests(unittest.TestCase):
    def test_protected_business_files_are_unchanged(self):
        contract=json.loads((ROOT/'docs/visual-2026-12-09/protected-artifacts.json').read_text())
        for name,digest in contract.items():
            with self.subTest(path=name), (ROOT/name).open('rb') as stream:
                self.assertEqual(hashlib.file_digest(stream,'sha256').hexdigest(),digest)

    def test_chart_records_match_published_version(self):
        source=subprocess.check_output(['git','show','d2f577b:dashboard/charts.py'],cwd=ROOT).decode('utf-8')
        original=types.ModuleType('published_charts')
        exec(compile(source,'published_charts','exec'),original.__dict__)
        # Isolated chart fixtures; never used as dashboard transaction data.
        trend=pd.DataFrame({'Hour':[0,2,4],'Transactions':[10,20,30],'Fraud':[1,0,2],'Fraud rate':[.1,0,2/30]})
        hist=pd.DataFrame({'From':[0,0],'To':[1,1],'Class':['Legitimate','Fraud'],'Count':[10,1],'Share':[1.,1.]})
        importance=pd.DataFrame({'Feature':['V14','V17'],'Importance':[.6,.4]})
        jobs=[('trend',(trend,)),('distribution',(hist,'Amount')),('importance',(importance,)),
              ('roc',([0,1,0,1],[.1,.8,.2,.9])),('pr',([0,1,0,1],[.1,.8,.2,.9]))]
        def data_nodes(value):
            if isinstance(value,dict):
                return ([value['data']] if 'data' in value else [])+sum((data_nodes(v) for k,v in value.items() if k!='data'),[])
            if isinstance(value,list): return sum((data_nodes(v) for v in value),[])
            return []
        for name,args in jobs:
            with self.subTest(chart=name):
                self.assertEqual(data_nodes(getattr(charts,name)(*args).to_dict()),data_nodes(getattr(original,name)(*args).to_dict()))

if __name__=='__main__': unittest.main()
