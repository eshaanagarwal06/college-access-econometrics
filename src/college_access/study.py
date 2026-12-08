"""Standalone HSLS:09 selective-college study; aggregate output only."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
from .study_models import estimate, interval

BASE='W4W1STU'
PANEL='W4W1W2W3STU'
ALTERNATIVE='W4STUDENT'
WEIGHTS=[BASE,PANEL,ALTERNATIVE]
RIDGE=0.16
RIDGE_SENSITIVITY=(0.04,0.64)
FIELDS=['STU_ID','X1SESQ5','X2SESQ5','X4PS1SELECT','S4EVRATNDCLG',
        'X1SEX','X1RACE','X1CONTROL','X1LOCALE','X1DUALLANG','X1TXMTSCOR','X1STUEDEXPCT','X3TGPATOT']
CODES={'X1SESQ5':range(1,6),'X2SESQ5':range(1,6),'X4PS1SELECT':range(1,7),
       'S4EVRATNDCLG':[0,1],'X1SEX':[1,2],'X1RACE':range(1,9),'X1CONTROL':[1,2,3],
       'X1LOCALE':range(1,5),'X1DUALLANG':[1,2,3],'X1STUEDEXPCT':range(1,12)}
COVARS=['sex','race','sector','locale','language','math10','expectation']
SES='C(ses, Treatment(reference=1))'
DEM='C(sex, Treatment(reference=1)) + C(race, Treatment(reference=8)) + C(language, Treatment(reference=1))'
SCHOOL='C(sector, Treatment(reference=1)) + C(locale, Treatment(reference=1))'
ACADEMIC='math10 + C(expectation, Treatment(reference=2))'
CORE=f'{SES} + {DEM} + {SCHOOL} + {ACADEMIC}'


def repcols(weight):
    return [f'{weight}{i:03d}' for i in range(1,201)]


def load(path):
    return pd.read_stata(path,columns=FIELDS+[c for w in WEIGHTS for c in [w,*repcols(w)]],convert_categoricals=False)


def prepare(raw):
    d=raw.copy()
    if d.STU_ID.isna().any() or d.STU_ID.duplicated().any():
        raise ValueError('Student identifiers must be unique and nonmissing')
    for c,allowed in CODES.items():
        x=pd.to_numeric(d[c],errors='raise')
        unexpected=x[x.notna() & x.ge(0) & ~x.isin(allowed)]
        if len(unexpected): raise ValueError(f'Unexpected valid code for {c}: {sorted(unexpected.unique())}')
        d[c]=x.where(x.isin(allowed))
    # Negative math codes are documented nonresponse; score is already standardized by NCES.
    math=pd.to_numeric(d.X1TXMTSCOR,errors='raise')
    d['math10']=math.where(math>=0)/10
    gpa=pd.to_numeric(d.X3TGPATOT,errors='raise')
    if (gpa>4).any(): raise ValueError('GPA exceeds four')
    d['gpa']=gpa.where(gpa.between(0,4))
    d['gpa_centered']=d.gpa-3
    d['ses']=d.X1SESQ5
    d['ses_later']=d.X2SESQ5
    d['sex']=d.X1SEX; d['race']=d.X1RACE
    # Predefined pooling by survey meaning, not by observed outcomes.
    d['sector']=d.X1CONTROL.map({1:1,2:2,3:2})
    d['locale']=d.X1LOCALE
    d['language']=d.X1DUALLANG.map({1:1,2:2,3:2})
    d['expectation']=d.X1STUEDEXPCT.map({1:1,2:1,3:1,4:1,5:2,6:2,7:3,8:3,9:3,10:3,11:4})
    # Code 4 = unclassified four-year: do not call it known nonselective in primary analysis.
    d['selective']=d.X4PS1SELECT.map({1:1,2:0,3:0,5:0,6:0})
    d['selective_including_unclassified']=d.X4PS1SELECT.map({1:1,2:0,3:0,4:0,5:0,6:0})
    d['participation']=d.S4EVRATNDCLG
    return d


def get_sample(d,weight,outcome,covars,extra=()):
    eligible=d.loc[np.isfinite(d[weight]) & d[weight].gt(0)]
    observed=eligible.dropna(subset=['ses',outcome]); sample=observed.dropna(subset=[*covars,*extra]).copy()
    if not len(sample): raise ValueError(f'Empty sample: {weight}/{outcome}')
    return sample,[('raw',len(d)),('positive_weight',len(eligible)),('observed_ses_and_outcome',len(observed)),('complete_covariates',len(sample))]


def scenarios(gpas=None):
    if gpas is None: return [('overall',{'ses':q}) for q in range(1,6)]
    return [(f'GPA {g:.1f}',{'ses':q,'gpa_centered':g-3}) for g in gpas for q in range(1,6)]


def observed_rates(d,weight,outcome,label):
    rows=[]
    for q,g in d.groupby('ses'):
        w=g[[weight,*repcols(weight)]].to_numpy(float).T; y=g[outcome].to_numpy(float)
        if not np.isfinite(w).all() or (w<0).any() or (w.sum(axis=1)<=0).any(): raise ValueError('Invalid rate weights')
        p=(w@y)/w.sum(axis=1); se=np.sqrt(np.mean((p[1:]-p[0])**2)); lo,hi=interval(p[0],se)
        rows.append(dict(analysis=label,ses=int(q),n=len(g),probability=p[0],std_error=se,ci_low=lo,ci_high=hi))
    return rows


def run(raw,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    d=prepare(raw); tables={k:[] for k in ['coefficients','predictive_margins','ses_gaps','model_summary','sample_flow','observed_rates','missingness','gpa_support']}
    def sample(label,weight,outcome,covars=COVARS,extra=()):
        s,flow=get_sample(d,weight,outcome,covars,extra)
        tables['sample_flow'].extend(dict(analysis=label,weight=weight,stage=a,n=n) for a,n in flow)
        return s
    def model(name,s,rhs,weight,outcome='selective',family='logit',grid=None,ridge=None):
        penalty = (RIDGE if family=='logit' else 0.) if ridge is None else ridge
        print(f'Estimating {name} ({len(s):,} observations, 200 BRR replicates, lambda={penalty:g})',flush=True)
        c,m,g,info=estimate(s,rhs,outcome,weight,repcols(weight),scenarios(grid),family,ridge=penalty)
        for key,t in [('coefficients',c),('predictive_margins',m),('ses_gaps',g)]:
            tables[key].extend(t.assign(model=name,weight=weight).to_dict('records'))
        tables['model_summary'].append(dict(model=name,weight=weight,**info))
    main=sample('primary',BASE,'selective')
    for name,rhs in [('M1_SES',SES),('M2_demographics',f'{SES} + {DEM}'),('M3_school',f'{SES} + {DEM} + {SCHOOL}'),('M4_preparation',CORE)]:
        model(name,main,rhs,BASE)
    model('S1_LPM',main,CORE,BASE,family='linear')
    for penalty in RIDGE_SENSITIVITY:
        model(f'S5_ridge_{penalty:g}',main,CORE,BASE,ridge=penalty)
    # Include unclassified four-year colleges as not confirmed highly selective, alternative definition.
    alt=sample('unclassified_included',BASE,'selective_including_unclassified')
    model('S2_unclassified_included',alt,CORE,BASE,'selective_including_unclassified')
    # Weight sensitivity on common positive-weight support, no sample switching between fits.
    common=main.loc[main[ALTERNATIVE].gt(0)&np.isfinite(main[ALTERNATIVE])].copy()
    model('S3_common_BASE_weight',common,CORE,BASE)
    model('S4_common_F2_weight',common,CORE,ALTERNATIVE)
    # GPA is a transcript measure. PANEL covers student survey rounds, not transcript nonresponse.
    # These models are exploratory conditional complete-case estimates, not nationally representative GPA effects.
    ext=sample('GPA_and_later_SES',PANEL,'selective',extra=['gpa','ses_later'])
    model('E1_GPA_sample_baseline',ext,CORE,PANEL)
    model('E2_GPA_adjusted',ext,CORE+' + gpa_centered',PANEL)
    model('E3_GPA_interaction',ext,CORE.replace(SES,SES+' * gpa_centered',1),PANEL,grid=[2.5,3.,3.5,4.])
    model('E4_later_SES',ext.assign(ses=ext.ses_later),CORE+' + gpa_centered',PANEL)
    for q,g in ext.groupby('ses'):
        for x in [2.5,3.,3.5,4.]:
            h=g.loc[g.gpa.between(x-.25,x+.25)]
            tables['gpa_support'].append(dict(ses=int(q),gpa=x,n=len(h),weight_sum=h[PANEL].sum()))
    # Participation is a separate February 2016 survey outcome, not inferred from missing selectivity.
    part=sample('participation',BASE,'participation',covars=[])
    tables['observed_rates'].extend(observed_rates(part,BASE,'participation','ever_attended_by_Feb2016'))
    rawsel=sample('selectivity_observed',BASE,'selective',covars=[])
    tables['observed_rates'].extend(observed_rates(rawsel,BASE,'selective','classified_first_destination'))
    tables['observed_rates'].extend(observed_rates(main,BASE,'selective','primary_complete_case'))
    eligible=d.loc[np.isfinite(d[BASE]) & d[BASE].gt(0) & d.ses.notna()]
    for q,g in eligible.groupby('ses'):
        for c in ['X4PS1SELECT','selective','participation',*COVARS,'gpa','ses_later']:
            miss=g[c].isna(); tables['missingness'].append(dict(ses=int(q),variable=c,n=len(g),missing_n=int(miss.sum()),weighted_missing_rate=np.average(miss,weights=g[BASE])))
    for key,records in tables.items(): pd.DataFrame(records).to_csv(out/f'{key}.csv',index=False)
    return {key:len(rows) for key,rows in tables.items()}


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('results/study'))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    # Avoid mixing old successful outputs with failed runs.
    if any(a.out.iterdir()): raise SystemExit(f'Output directory must be empty: {a.out}')
    meta=dict(status='running',input_file=a.input.name,input_sha256=sha256(a.input),python=platform.python_version(),packages={x:importlib.metadata.version(x) for x in ['numpy','pandas','scipy','patsy']},brr={'replicates':200,'scale':1/200,'center':'full estimate'},ridge={'lambda':RIDGE,'sensitivity':list(RIDGE_SENSITIVITY),'weight_normalization':'sum equals fixed domain n','intercept_penalized':False},code_sha256={name:sha256(Path(__file__).with_name(name)) for name in ['study.py','study_models.py']})
    manifest=a.out/'manifest.json';manifest.write_text(json.dumps(meta,indent=2)+'\n')
    try:
        meta['output_rows']=run(load(a.input),a.out);meta['status']='complete'
    except Exception as exc:
        meta['status']='failed';meta['error']=str(exc);raise
    finally:manifest.write_text(json.dumps(meta,indent=2)+'\n')
    print(f'Study outputs: {a.out}')

if __name__=='__main__':main()
