import numpy as np
from experiment import fixture,run

def test_fixture():
    assert len(fixture())==480
    assert fixture()==fixture()

def test_oracle_and_metrics():
    rows=run(fixture()); oracle=next(r for r in rows if r['router']=='oracle')
    assert abs(oracle['regret'])<1e-10
    assert all(r['regret']>=-1e-10 and 0<=r['quality']<=1 for r in rows)
    assert all(r['utility']<=oracle['utility']+1e-10 for r in rows)

def test_reproducibility():
    assert run(fixture())==run(fixture())
