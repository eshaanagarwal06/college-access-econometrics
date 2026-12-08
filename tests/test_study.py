import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
import statsmodels.api as sm
from college_access.study_models import brr_cov,fit_logit,estimate
from college_access.study import prepare,repcols,BASE,PANEL,ALTERNATIVE,run


def test_brr_full_estimate_centering():
    point=np.array([2.,3.]);r=np.array([[1.,5.],[4.,3.]])
    np.testing.assert_allclose(brr_cov(point,r),[[2.5,-1],[-1,2]])


def test_logit_matches_independent_statsmodels_and_weight_scaling():
    rng=np.random.default_rng(88);x=np.column_stack([np.ones(900),rng.normal(size=900)])
    y=rng.binomial(1,expit(x@[-.3,.7]));w=rng.uniform(.5,3,len(y))
    b=fit_logit(x,y,w)
    ref=sm.GLM(y,x,family=sm.families.Binomial(),freq_weights=w).fit().params
    np.testing.assert_allclose(b,ref,atol=1e-7)
    np.testing.assert_allclose(b,fit_logit(x,y,100*w),atol=1e-10)


def test_categorical_unadjusted_margins_and_gap_match_direct_rates():
    d=pd.DataFrame({'ses':np.repeat(np.arange(1,6),8),'y':np.tile([0,1,1,0,0,1,0,1],5),'w':np.arange(1,41)})
    d['r1']=d.w*np.tile([1,2],20);d['r2']=d.w*np.tile([2,1],20)
    _,m,g,_=estimate(d,'C(ses)','y','w',['r1','r2'],[('overall',{'ses':q}) for q in range(1,6)])
    direct=np.array([[np.average(s.y,weights=s[c]) for _,s in d.groupby('ses')] for c in ['w','r1','r2']])
    np.testing.assert_allclose(m.probability,direct[0],atol=1e-8)
    np.testing.assert_allclose(m.std_error,np.sqrt(np.mean((direct[1:]-direct[0])**2,axis=0)),atol=1e-8)
    gaps=direct[:,-1]-direct[:,0]
    assert g.std_error.iloc[0]==pytest.approx(np.sqrt(np.mean((gaps[1:]-gaps[0])**2)),abs=1e-8)


def fake(n=800):
    rng=np.random.default_rng(42)
    d=pd.DataFrame({'STU_ID':np.arange(n),'X1SESQ5':rng.integers(1,6,n),'X2SESQ5':rng.integers(1,6,n),'X4PS1SELECT':rng.integers(1,7,n),'S4EVRATNDCLG':rng.integers(0,2,n),'X1SEX':rng.integers(1,3,n),'X1RACE':rng.integers(1,9,n),'X1CONTROL':rng.integers(1,4,n),'X1LOCALE':rng.integers(1,5,n),'X1DUALLANG':rng.integers(1,4,n),'X1TXMTSCOR':rng.normal(50,7,n),'X1STUEDEXPCT':rng.integers(1,12,n),'X3TGPATOT':rng.uniform(1,4,n)})
    weights={}
    for w in [BASE,PANEL,ALTERNATIVE]:
        weights[w]=rng.uniform(1,3,n)
        for c in repcols(w): weights[c]=weights[w]*rng.uniform(.5,1.5,n)
    return pd.concat([d,pd.DataFrame(weights)],axis=1)


def test_outcome_coding_and_missing_values():
    d=fake(6);d['X4PS1SELECT']=[1,2,4,5,-7,-9];d['S4EVRATNDCLG']=[1,1,1,1,0,-8];d.loc[0,'X3TGPATOT']=-1
    p=prepare(d)
    assert p.selective.iloc[0]==1 and p.selective.iloc[1]==0 and pd.isna(p.selective.iloc[2]) and p.selective.iloc[3]==0
    assert p.selective_including_unclassified.iloc[2]==0
    assert pd.isna(p.selective.iloc[4]) and p.participation.iloc[4]==0
    assert pd.isna(p.gpa.iloc[0])


def test_failed_replicate_is_not_silently_dropped():
    d=pd.DataFrame({'ses':np.repeat(np.arange(1,6),4),'y':np.tile([0,1,0,1],5),'w':1.,'r1':1.,'r2':0.})
    with pytest.raises(ValueError,match='weights'):
        estimate(d,'C(ses)','y','w',['r1','r2'],[('overall',{'ses':q}) for q in range(1,6)])


def test_end_to_end_synthetic(tmp_path):
    outputs=run(fake(),tmp_path)
    assert outputs['model_summary']==14
    m=pd.read_csv(tmp_path/'model_summary.csv');assert (m.replicates==200).all()
    assert m.iloc[:4].n.nunique()==1
    assert outputs['gpa_support']==20


def test_ridge_separation_and_weight_scaling():
    # Rare group has no events in one replicate but remains in the domain.
    x=np.column_stack([np.ones(12),np.repeat([0.,1.],6)])
    y=np.array([0,1,0,1,0,1,0,0,0,0,0,1.])
    w=np.ones(12);w[-1]=0
    b=fit_logit(x,y,w,ridge=.16)
    assert np.isfinite(b).all() and b[1]<0
    np.testing.assert_allclose(b,fit_logit(x,y,w*200,ridge=.16),atol=1e-9)
    # Independent optimizer for the same normalized penalized objective.
    from scipy.optimize import minimize
    wn=w/w.mean()
    def fun(v):return np.sum(wn*np.logaddexp(0,(1-2*y)*(x@v)))+.08*v[1]**2
    ref=minimize(fun,np.zeros(2),method='BFGS',tol=1e-8)
    np.testing.assert_allclose(b,ref.x,atol=2e-6)


def test_ridge_brr_retains_separated_and_absent_category():
    d=pd.DataFrame({'ses':np.repeat(np.arange(1,6),12),'rare':np.tile([0]*10+[1,1],5),'y':np.tile([0,1]*6,5),'w':1.})
    d['r1']=np.where((d.rare==1)&(d.y==1),0.,1.)
    d['r2']=np.where(d.rare==1,0.,1.)
    c,m,g,info=estimate(d,'C(ses)+C(rare)','y','w',['r1','r2'],[('overall',{'ses':q}) for q in range(1,6)],ridge=.16)
    assert info['replicates']==2 and info['n']==60 and info['ridge_lambda']==.16
    assert np.isfinite(m[['probability','std_error']]).all().all()
    assert np.isfinite(c.estimate).all() and c.p_normal.isna().all()
