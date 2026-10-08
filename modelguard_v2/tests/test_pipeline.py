import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from backend.core.audit_pipeline import run_audit, validate_dataset


def sample():
    return pd.DataFrame({
        'age':[18,19,20,21,22,23,24,25,26,27,28,29],
        'gender':['F','M']*6,
        'income':[20,22,25,30,32,28,40,42,35,31,45,50],
        'target':['A','B','A','B','A','B','A','B','A','B','A','B']
    })

def test_validation():
    r=validate_dataset(sample(),'target')
    assert r['valid']

def test_audit_end_to_end():
    r=run_audit(sample(),'target','gender','sample.csv')
    assert r['status']=='completed'
    assert 0 <= r['overall_score'] <= 100
    assert 'model' in r and 'quality' in r and 'findings' in r
