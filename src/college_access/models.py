"""Weighted point estimates and respondent-level sandwich inference.

This is not a full complex-survey variance estimator. Stata finite-sample
corrections and separation behavior must be checked on the original data.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from scipy.special import expit, ndtr, xlogy, xlog1py
from scipy.stats import norm
from .data import CATEGORICAL, WEIGHT

Y = 'selective_inst'
SIMPLE = 'ses_quint'
OTHER = 'z_math + lang_minority + ' + ' + '.join(f'C({c})' for c in CATEGORICAL)
FULL = f'ses_quint + X3TGPATOT + {OTHER}'
INTERACTION = f'ses_quint * X3TGPATOT + {OTHER}'


def weights(d):
    w = d[WEIGHT].to_numpy(float)
    return w / w.mean()  # invariant to arbitrary rescaling of survey weights


def design(d, rhs):
    x = patsy.dmatrix(rhs, d, return_type='dataframe', NA_action='raise')
    if np.linalg.matrix_rank(x.to_numpy()) != x.shape[1]:
        raise ValueError(f'Rank-deficient design: {rhs}. Inspect omitted levels.')
    return x


def remove_pure_levels(d):
    """Approximate Stata's pure-factor-level prediction handling.

    Remove observations from levels whose outcomes are all 0 or all 1,
    iterating until stable. This does not detect arbitrary linear separation.
    """
    d = d.copy()
    audit = []
    while True:
        changed = False
        for c in CATEGORICAL:
            for level, group in d.groupby(c):
                if group[Y].nunique() == 1:
                    audit.append({'variable': c, 'level': int(level), 'n_dropped': len(group), 'outcome': int(group[Y].iloc[0])})
                    d = d.loc[d[c] != level].copy()
                    changed = True
        if not changed:
            break
        if d[Y].nunique() < 2:
            raise ValueError('Pure-level removal left no variation in outcome.')
    return d, audit


@dataclass
class Fit:
    name: str
    family: str
    params: np.ndarray
    cov: np.ndarray
    design_info: object
    data: pd.DataFrame
    fit_stat: float
    fit_stat_name: str

    @property
    def names(self):
        return self.design_info.column_names

    def coefficients(self):
        se = np.sqrt(np.maximum(np.diag(self.cov), 0))
        z = self.params / se
        return pd.DataFrame({'model': self.name, 'term': self.names, 'estimate': self.params,
                             'std_error': se, 'statistic': z, 'p_normal': 2*norm.sf(abs(z)),
                             'ci_low': self.params-1.96*se, 'ci_high': self.params+1.96*se})


def linear(name, d, rhs):
    xdf = design(d, rhs); x = xdf.to_numpy(); y = d[Y].to_numpy(float); w = weights(d)
    n,k = x.shape
    bread = np.linalg.inv(x.T @ (w[:,None]*x))
    b = bread @ (x.T @ (w*y))
    resid = y-x@b
    scores = x*(w*resid)[:,None]
    cov = n/(n-k) * bread @ (scores.T@scores) @ bread
    r2 = 1 - np.sum(w*resid**2)/np.sum(w*(y-np.average(y, weights=w))**2)
    return Fit(name,'linear',b,cov,xdf.design_info,d,r2,'r2')


def binary(name, d, rhs, family='logit'):
    xdf = design(d,rhs); x=xdf.to_numpy(); y=d[Y].to_numpy(float); w=weights(d)
    link = sm.families.links.Logit() if family=='logit' else sm.families.links.Probit()
    model = sm.GLM(y,x,family=sm.families.Binomial(link=link),freq_weights=w)
    fit = model.fit(maxiter=200, tol=1e-11)
    if not fit.converged or not np.isfinite(fit.params).all() or np.max(abs(fit.params))>40:
        raise RuntimeError(f'{name} failed convergence/separation checks.')
    b = np.asarray(fit.params)
    bread = np.linalg.inv(-model.hessian(b, scale=1., observed=True))
    scores = model.score_obs(b,scale=1.)
    # One weighted score per student, not replicated frequency observations.
    n=len(d)
    cov = n/(n-1) * bread @ (scores.T@scores) @ bread
    mu = np.clip(model.predict(b),1e-15,1-1e-15)
    p0=np.average(y,weights=w)
    ll=np.sum(w*(xlogy(y,mu)+xlog1py(1-y,-mu)))
    ll0=np.sum(w*(xlogy(y,p0)+xlog1py(1-y,-p0)))
    return Fit(name,family,b,cov,xdf.design_info,d,1-ll/ll0,'mcfadden_pseudo_r2')


def margin(fit, **values):
    """Average model prediction and its delta-method gradient over fit sample."""
    d=fit.data.assign(**values)
    x=np.asarray(patsy.build_design_matrices([fit.design_info],d)[0])
    eta=x@fit.params
    if fit.family=='logit':
        p=expit(eta); deriv=p*(1-p)
    elif fit.family=='probit':
        p=ndtr(eta); deriv=norm.pdf(eta)
    else:
        p=eta; deriv=np.ones(len(eta))
    w=weights(d)
    return float(np.average(p,weights=w)), np.average(x*deriv[:,None],axis=0,weights=w)


def margin_record(fit, **values):
    p,g=margin(fit,**values)
    se=np.sqrt(max(0,g@fit.cov@g))
    return {'model':fit.name, **values,'probability':p,'std_error':se,
            'ci_low':p-1.96*se,'ci_high':p+1.96*se}


def gap_record(fit, **values):
    lo,gl=margin(fit,ses_quint=1,**values); hi,gh=margin(fit,ses_quint=5,**values)
    g=gh-gl; se=np.sqrt(max(0,g@fit.cov@g)); gap=hi-lo
    return {'model':fit.name,**values,'gap_5_minus_1':gap,'std_error':se,
            'ci_low':gap-1.96*se,'ci_high':gap+1.96*se}


def two_stage_least_squares(d):
    """Weighted 2SLS; baseline SES as instrument, same controls as full LPM."""
    d=d.dropna(subset=['X1SESQ5']).copy()
    if not d.X1SESQ5.isin(range(1,6)).all():
        raise ValueError('Unexpected baseline SES code.')
    xdf=design(d,FULL); x=xdf.to_numpy(); y=d[Y].to_numpy(float); w=weights(d)
    j=xdf.columns.get_loc('ses_quint'); z=x.copy(); z[:,j]=d.X1SESQ5.to_numpy()
    if np.linalg.matrix_rank(z)!=z.shape[1]:
        raise ValueError('Rank-deficient instrument design.')
    n,k=x.shape
    # Xhat = weighted projection of regressors onto instruments.
    zz_inv=np.linalg.inv(z.T@(w[:,None]*z))
    xhat=z@zz_inv@(z.T@(w[:,None]*x))
    bread=np.linalg.inv(xhat.T@(w[:,None]*xhat))
    b=bread@(xhat.T@(w*y)); resid=y-x@b
    scores=xhat*(w*resid)[:,None]
    cov=n/(n-k)*bread@(scores.T@scores)@bread
    fs=zz_inv@(z.T@(w*x[:,j])); v=x[:,j]-z@fs
    fs_scores=z*(w*v)[:,None]
    fs_cov=n/(n-k)*zz_inv@(fs_scores.T@fs_scores)@zz_inv
    f=float(fs[j]**2/fs_cov[j,j])
    r2=1-np.sum(w*resid**2)/np.sum(w*(y-np.average(y,weights=w))**2)
    ols=linear('LPM_IV_sample',d,FULL)
    # Regression-based endogeneity check, not the paper's warned Hausman test.
    cf=linear('control_function',d.assign(first_stage_residual=v), FULL+' + first_stage_residual')
    ci=cf.names.index('first_stage_residual'); cf_z=cf.params[ci]/np.sqrt(cf.cov[ci,ci])
    diag={'n':n,'first_stage_slope':float(fs[j]),'first_stage_robust_wald_F':f,
          'control_function_robust_normal_p':float(2*norm.sf(abs(cf_z))),
          'warning':'Instrument relevance does not establish exclusion. Baseline SES can affect later enrollment directly.'}
    return Fit('LPM_IV','linear',b,cov,xdf.design_info,d,r2,'r2'),ols,diag
