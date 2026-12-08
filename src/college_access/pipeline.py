"""Command-line replication pipeline. Exports aggregate results only."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2
from .data import load_raw, clean_data, WEIGHT, COMPLETE
from .models import (SIMPLE, FULL, INTERACTION, linear, binary, remove_pure_levels,
                     margin_record, gap_record, two_stage_least_squares)

# Source: original paper's regression table (pp. 18–19), margins (pp. 24–28),
# and IV discussion (pp. 16–17). Benchmark tolerances are diagnostic, not proof.
BENCHMARKS = [
    ('LPM_simple','n',9334,0), ('logit_simple','n',9334,0),
    ('probit_simple','n',9334,0), ('logit_full','n',9298,0),
    ('logit_interact','n',9298,0),
    ('LPM_simple','Intercept',-.06372672,.0001),
    ('LPM_simple','ses_quint',.0753124,.0001),
    ('logit_simple','ses_quint',.59181662,.0001),
    ('probit_simple','ses_quint',.31592824,.0001),
    ('logit_full','ses_quint',.0968551,.0001),
    ('logit_interact','ses_quint:X3TGPATOT',-.22743259,.0001),
    ('LPM_simple','r2',.0729,.0001),
    ('logit_simple','mcfadden_pseudo_r2',.0833,.0001),
    ('probit_simple','mcfadden_pseudo_r2',.0813,.0001),
    ('logit_full','mcfadden_pseudo_r2',.3224,.0001),
    ('logit_interact','mcfadden_pseudo_r2',.3242,.0001),
    ('LPM_simple','se:ses_quint',.0057,.0001),
    ('logit_simple','se:ses_quint',.0694,.0001),
    ('probit_simple','se:ses_quint',.0370,.0001),
    ('logit_full','se:ses_quint',.0589,.0001),
    ('LPM_full','ses_quint',.009,.001), ('LPM_IV','ses_quint',.027,.001),
    ('logit_simple','margin:1',.0450333,.0002),
    ('logit_simple','margin:5',.3346991,.0002),
    ('logit_full','margin:1',.1628697,.0002),
    ('logit_full','margin:5',.2027112,.0002),
]


def benchmark_report(fits, margins):
    by_name={f.name:f for f in fits}; records=[]
    for model,metric,expected,tolerance in BENCHMARKS:
        f=by_name[model]
        if metric=='n': actual=len(f.data)
        elif metric==f.fit_stat_name: actual=f.fit_stat
        elif metric.startswith('se:'):
            actual=np.sqrt(f.cov[f.names.index(metric[3:]),f.names.index(metric[3:])])
        elif metric.startswith('margin:'):
            actual=margins.loc[(margins.model==model)&(margins.ses_quint==int(metric[7:])), 'probability'].iloc[0]
        else: actual=f.params[f.names.index(metric)]
        records.append({'model':model,'metric':metric,'expected_stata':expected,'actual_python':actual,
                        'absolute_error':abs(actual-expected),'tolerance':tolerance,
                        'pass':bool(abs(actual-expected)<=tolerance)})
    return pd.DataFrame(records)


def descriptives(d):
    rows=[]; w=d[WEIGHT].to_numpy(float)
    for c in COMPLETE:
        a=d[c].to_numpy(float)
        m=np.average(a,weights=w)
        rows.append({'variable':c,'n':len(a),'mean_unweighted':a.mean(),'sd_unweighted':a.std(ddof=1),
                     'mean_weighted':m,'sd_weighted_population':np.sqrt(np.average((a-m)**2,weights=w)),
                     'min':a.min(),'max':a.max()})
    return pd.DataFrame(rows)


def raw_rates(d):
    rows=[]
    for q,g in d.groupby('ses_quint'):
        rows.append({'ses_quint':int(q),'n':len(g),'observed_rate_unweighted':g.selective_inst.mean(),
                     'observed_rate_weighted':np.average(g.selective_inst,weights=g[WEIGHT])})
    return pd.DataFrame(rows)


def wald(fit, terms):
    ids=[fit.names.index(term) for term in terms]
    b=fit.params[ids]; c=fit.cov[np.ix_(ids,ids)]
    stat=float(b@np.linalg.solve(c,b))
    return {'terms':terms,'chi2':stat,'df':len(ids),'p':float(chi2.sf(stat,len(ids)))}


def run(raw, out, check_original=True):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    d,flow=clean_data(raw)
    nonlinear,audit=remove_pure_levels(d)
    # Store selection logs before estimation so failures can be investigated.
    flow.to_csv(out/'sample_flow.csv',index=False)
    pd.DataFrame(audit,columns=['variable','level','n_dropped','outcome']).to_csv(out/'nonlinear_dropped_levels.csv',index=False)
    descriptives(d).to_csv(out/'descriptive_statistics.csv',index=False)
    raw_rates(d).to_csv(out/'observed_ses_rates.csv',index=False)
    d[['selective_inst','ses_quint','X3TGPATOT','z_math']].corr().to_csv(out/'correlations_unweighted.csv')
    fits=[linear('LPM_simple',d,SIMPLE),binary('logit_simple',d,SIMPLE),
          binary('probit_simple',d,SIMPLE,'probit'),binary('logit_full',nonlinear,FULL),
          binary('logit_interact',nonlinear,INTERACTION),linear('LPM_full',d,FULL)]
    iv,ols,iv_diag=two_stage_least_squares(d); fits.extend([iv,ols])
    pd.concat([f.coefficients() for f in fits],ignore_index=True).to_csv(out/'coefficients.csv',index=False)
    pd.DataFrame([{'model':f.name,'n':len(f.data),'fit_stat':f.fit_stat,'fit_stat_name':f.fit_stat_name} for f in fits]).to_csv(out/'model_summary.csv',index=False)
    margins=[]; gaps=[]
    for f in fits[1:4]:
        margins.extend(margin_record(f,ses_quint=q) for q in range(1,6))
        gaps.append(gap_record(f))
    for gpa in (2.5,3.,3.5,4.):
        margins.extend(margin_record(fits[4],ses_quint=q,X3TGPATOT=gpa) for q in range(1,6))
        gaps.append(gap_record(fits[4],X3TGPATOT=gpa))
    m=pd.DataFrame(margins)
    m.to_csv(out/'predictive_margins.csv',index=False)
    pd.DataFrame(gaps).to_csv(out/'ses_gaps.csv',index=False)
    full=fits[3]; race=[t for t in full.names if t.startswith('C(X2RACE)')]
    diagnostics={'iv':iv_diag,'full_logit_ses':wald(full,['ses_quint']),
                 'full_logit_all_race_indicators':wald(full,race) if race else None,
                 'notes':['Respondent-level robust covariance, not full survey design.',
                          'All race indicators are tested; the original paper tested only four.',
                          'Nonlinear pure-level removals are an approximation to Stata separation handling.',
                          'Confidence intervals are normal approximations; no causal identification is assumed.']}
    (out/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    if check_original:
        report=benchmark_report(fits,m); report.to_csv(out/'replication_checks.csv',index=False)
        print(f'Original-paper benchmarks: {report["pass"].sum()}/{len(report)} within tolerance.')
        return bool(report['pass'].all())
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True,help='Original HSLS student PETS/SR .dta file')
    parser.add_argument('--out',type=Path,default=Path('results'))
    args=parser.parse_args()
    ok=run(load_raw(args.input),args.out)
    print(f'Aggregate outputs: {args.out.resolve()}')
    if not ok:
        print('Some benchmarks differ. Inspect replication_checks.csv before interpreting results.')
        raise SystemExit(2)

if __name__=='__main__':
    main()
