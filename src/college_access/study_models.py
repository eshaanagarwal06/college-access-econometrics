"""Survey-weighted binary models and BRR inference (NCES 2018-140, eq. 6-1)."""
import numpy as np
import pandas as pd
import patsy
from scipy.special import expit
from scipy.stats import norm, chi2
from scipy.linalg import solve


def brr_cov(point, replicates):
    """Standard BRR centered on full-sample estimate; no Fay adjustment."""
    point = np.asarray(point, dtype=float)
    replicates = np.asarray(replicates, dtype=float)
    if replicates.ndim != 2 or replicates.shape[1:] != point.shape or len(replicates) < 2:
        raise ValueError('Invalid BRR dimensions')
    if not np.isfinite(point).all() or not np.isfinite(replicates).all():
        raise ValueError('Nonfinite BRR estimate')
    diff = replicates - point
    return diff.T @ diff / len(diff)


def fit_logit(x, y, weights, start=None, ridge=0.):
    """Newton scoring with backtracking; raises on failed fit, never drops rows."""
    x, y, w = map(lambda a: np.asarray(a, dtype=float), (x, y, weights))
    if not np.isfinite(x).all() or not np.isin(y, [0,1]).all() or not np.isfinite(w).all() or (w<0).any() or w.sum()<=0:
        raise ValueError('Invalid regression inputs')
    w = w / w.mean()  # fixed domain size, including zero-weight rows
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError('Invalid ridge penalty')
    if not np.all(x[:,0] == 1):
        raise ValueError('Expected intercept in first design column')
    penalty = np.full(x.shape[1], ridge, dtype=float)
    penalty[0] = 0.  # never penalize intercept
    if len(np.unique(y[w>0])) != 2:
        raise ValueError('Outcome has no variation in positive-weight sample')
    b = np.zeros(x.shape[1]) if start is None else np.array(start, dtype=float, copy=True)
    def loss(b):
        eta = x @ b
        return np.sum(w * np.logaddexp(0, (1-2*y)*eta)) + .5*np.dot(penalty*b,b)
    for _ in range(100):
        eta = x @ b; p = expit(eta)
        score = x.T @ (w*np.where(y==1,expit(-eta),-p)) - penalty*b
        a = x.T @ ((w*p*expit(-eta))[:,None]*x) + np.diag(penalty)
        if not np.isfinite(a).all() or np.linalg.cond(a)>1e12:
            raise RuntimeError('Ill-conditioned Hessian; possible separation or rank deficiency')
        delta = solve(a, score, assume_a='pos')
        if np.max(np.abs(delta)) < 1e-8 and np.max(np.abs(score))/w.sum() < 1e-8:
            if ridge == 0 and np.max(np.abs(b)) > 35:
                raise RuntimeError('Possible separation: coefficient exceeds 35')
            return b
        old = loss(b); step=1.
        while step>2**-25 and loss(b+step*delta)>old+1e-9:
            step *= .5
        if step<=2**-25:
            raise RuntimeError('Logit line search failed')
        b += step*delta
    raise RuntimeError('Logit did not converge')


def fit_lpm(x,y,w,start=None):
    w=np.asarray(w,dtype=float)
    if not np.isfinite(w).all() or (w<0).any() or w.sum()<=0:
        raise ValueError('Invalid regression weights')
    w=w/w.mean()
    a=x.T@(w[:,None]*x)
    if np.linalg.cond(a)>1e12:
        raise RuntimeError('Rank deficient or ill-conditioned LPM')
    return solve(a,x.T@(w*y),assume_a='pos')


def interval(point, se):
    z=norm.ppf(.975)
    return point-z*se, point+z*se


def summarize(point, replicates):
    se=np.sqrt(np.maximum(np.diag(brr_cov(point,replicates)),0))
    lo,hi=interval(point,se)
    return se,lo,hi


def estimate(d, rhs, outcome, weight, repcols, scenarios, family='logit', ridge=0.):
    """Refit every replicate and re-average predictions using that replicate's weights.

    Scenarios are (label, assignments). Contrasts always compare quintiles 5 and 1
    within a scenario group. No silent replicate omissions or coefficient-only SEs.
    """
    xdf=patsy.dmatrix(rhs,d,return_type='dataframe',NA_action='raise')
    x=np.asarray(xdf,dtype=float); y=d[outcome].to_numpy(float)
    if np.linalg.matrix_rank(x)!=x.shape[1]:
        raise ValueError(f'Rank-deficient design: {rhs}')
    w=d[[weight,*repcols]].to_numpy(float).T
    if not np.isfinite(w).all() or (w<0).any() or (w.sum(axis=1)<=0).any():
        raise ValueError('Invalid full or replicate weights')
    if (w[0]<=0).any():
        raise ValueError('Full weights must be positive within analysis sample')
    # Store designs in fixed order; calculate all scenario predictions at once.
    scenario_x=np.stack([np.asarray(patsy.build_design_matrices([xdf.design_info],d.assign(**a))[0]) for _,a in scenarios])
    if family not in ('logit','linear') or (family=='linear' and ridge!=0):
        raise ValueError('Invalid estimator/penalty combination')
    fitter=(lambda x,y,w,start=None: fit_logit(x,y,w,start=start,ridge=ridge)) if family=='logit' else fit_lpm
    pred=expit if family=='logit' else lambda x:x
    def predictions(b, wi):
        return np.average(pred(scenario_x@b),axis=1,weights=wi)
    b=fitter(x,y,w[0]); p=predictions(b,w[0]); bs=[]; ps=[]
    for j,wi in enumerate(w[1:],1):
        try:
            br=fitter(x,y,wi,start=b)
            bs.append(br); ps.append(predictions(br,wi))
        except Exception as exc:
            raise RuntimeError(f'BRR replicate {j} failed for {rhs}: {exc}') from exc
    bs=np.asarray(bs); ps=np.asarray(ps)
    se,lo,hi=summarize(b,bs)
    with np.errstate(divide='ignore',invalid='ignore'):
        pval=2*norm.sf(np.abs(b/se))
    # Penalized slopes are not ordinary MLE Wald tests; focus on margins.
    if ridge>0: pval=np.full_like(b,np.nan)
    coefficients=pd.DataFrame(dict(term=xdf.columns,estimate=b,std_error=se,ci_low=lo,ci_high=hi,p_normal=pval))
    se,lo,hi=summarize(p,ps)
    margins=pd.DataFrame([dict(scenario=s,**a) for s,a in scenarios]).assign(probability=p,std_error=se,ci_low=lo,ci_high=hi)
    gaps=[]
    for label in dict.fromkeys(s for s,_ in scenarios):
        i,j=[next(k for k,(s,a) in enumerate(scenarios) if s==label and a['ses']==q) for q in [1,5]]
        g=p[j]-p[i]; gr=ps[:,j]-ps[:,i]; gs=np.sqrt(np.mean((gr-g)**2)); gl,gh=interval(g,gs)
        gaps.append(dict(scenario=label,gap_5_minus_1=g,std_error=gs,ci_low=gl,ci_high=gh))
    return coefficients,margins,pd.DataFrame(gaps),dict(n=len(d),weight_sum=float(w[0].sum()),replicates=len(repcols),family=family,estimator='ridge_logit' if ridge>0 else family,ridge_lambda=ridge,rhs=rhs,outcome=outcome)
