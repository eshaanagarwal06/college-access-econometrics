import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from college_access.data import clean_data, WEIGHT, load_raw
from college_access.models import (linear,binary,margin,remove_pure_levels,
                                    two_stage_least_squares, SIMPLE)
from college_access.pipeline import run


def fake_raw(n=1800, seed=2026):
    """Artificial observations for software tests ONLY, not research evidence."""
    r=np.random.default_rng(seed)
    base=r.integers(1,6,n); ses=np.clip(base+r.integers(-1,2,n),1,5)
    math=r.normal(size=n); gpa=np.clip(2.8+.25*math+r.normal(0,.4,n),0,4)
    y=r.binomial(1,expit(-5+.25*ses+gpa+.4*math))
    return pd.DataFrame({'STU_ID':np.arange(n),WEIGHT:r.uniform(.2,4,n),
      'X4PS1SELECT':np.where(y,1,2),'X1TXMTSCOR':math,'X3TGPATOT':gpa,
      'X2SESQ5':ses,'X1SESQ5':base,'X2SEX':r.integers(1,3,n),
      'X2RACE':r.integers(1,9,n),'X1PAREDU':r.integers(1,8,n),
      'X1STUEDEXPCT':r.integers(1,12,n),'X1PAREDEXPCT':r.integers(1,12,n),
      'X1CONTROL':r.integers(1,3,n),'X1LOCALE':r.integers(1,5,n),'X2DUALLANG':r.integers(1,4,n)})


def test_cleaning_order_and_baseline_missing():
    raw=fake_raw(100)
    raw.loc[0,'X1SESQ5']=-9; raw.loc[1,'X2SESQ5']=-8
    raw.loc[2,'X4PS1SELECT']=-9; raw.loc[3,WEIGHT]=0
    raw.loc[4,'X1TXMTSCOR']=-9
    clean,flow=clean_data(raw)
    assert len(clean)==96
    assert np.isnan(clean.loc[clean.STU_ID==0,'X1SESQ5']).all()
    math=raw.X1TXMTSCOR.replace(-9,np.nan)
    row=clean.loc[clean.STU_ID==5].iloc[0]
    assert row.z_math==pytest.approx((math.iloc[5]-math.mean())/math.std(ddof=1))
    assert flow.iloc[-1].n==95


def test_weight_scale_invariance():
    d,_=clean_data(fake_raw())
    scaled=d.assign(**{WEIGHT:d[WEIGHT]*50})
    for estimator in [linear,binary]:
        a=estimator('a',d,SIMPLE); b=estimator('b',scaled,SIMPLE)
        np.testing.assert_allclose(a.params,b.params,rtol=1e-8)
        np.testing.assert_allclose(a.cov,b.cov,rtol=1e-8)


def test_weighted_lpm_and_logit_margin():
    d,_=clean_data(fake_raw())
    a=linear('a',d,SIMPLE)
    x=np.column_stack([np.ones(len(d)),d.ses_quint]); w=np.sqrt(d[WEIGHT])
    expected=np.linalg.lstsq(x*w.to_numpy()[:,None],d.selective_inst*w,rcond=None)[0]
    np.testing.assert_allclose(a.params,expected,atol=1e-10)
    b=binary('b',d,SIMPLE)
    p,g=margin(b,ses_quint=5)
    assert p==pytest.approx(expit(b.params[0]+5*b.params[1]))
    np.testing.assert_allclose(g,p*(1-p)*np.array([1,5]))


def test_pure_factor_level_removal():
    raw=fake_raw(); raw.loc[:9,'X1PAREDEXPCT']=99; raw.loc[:9,'X4PS1SELECT']=2
    d,_=clean_data(raw); filtered,log=remove_pure_levels(d)
    assert len(filtered)==len(d)-10
    assert log==[{'variable':'X1PAREDEXPCT','level':99,'n_dropped':10,'outcome':0}]


def test_iv_matches_weighted_two_stage_and_common_sample():
    raw=fake_raw(); raw.loc[0,'X1SESQ5']=-9
    d,_=clean_data(raw); iv,ols,diag=two_stage_least_squares(d)
    assert len(iv.data)==len(ols.data)==len(d)-1
    assert diag['first_stage_robust_wald_F']>0
    assert np.isfinite(iv.cov).all()
    # In a just-identified model, weighted IV moment conditions are zero.
    import patsy
    from college_access.models import FULL
    x=np.asarray(patsy.dmatrix(FULL,iv.data)); z=x.copy()
    z[:,iv.names.index('ses_quint')]=iv.data.X1SESQ5
    err=iv.data.selective_inst.to_numpy()-x@iv.params
    np.testing.assert_allclose(z.T@(iv.data[WEIGHT]*err),0,atol=1e-7)


def test_pipeline_from_dta(tmp_path):
    raw=fake_raw(); path=tmp_path/'fake.dta'; raw.to_stata(path,write_index=False)
    assert run(load_raw(path),tmp_path/'out',check_original=False)
    out=tmp_path/'out'
    assert len(pd.read_csv(out/'model_summary.csv'))==8
    assert len(pd.read_csv(out/'predictive_margins.csv'))==35
    assert len(pd.read_csv(out/'ses_gaps.csv'))==7
    assert not (out/'replication_checks.csv').exists()
    assert 'STU_ID' not in (out/'coefficients.csv').read_text()
