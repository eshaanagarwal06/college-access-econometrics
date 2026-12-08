"""Reconstruct the analytic sample from the original Stata do-file (pp. 40–43)."""
from pathlib import Path
import numpy as np
import pandas as pd

WEIGHT = 'W4STUDENT'
RAW = ['STU_ID', WEIGHT, 'X4PS1SELECT', 'X1TXMTSCOR', 'X3TGPATOT',
       'X2SESQ5', 'X1SESQ5', 'X2SEX', 'X2RACE', 'X1PAREDU',
       'X1STUEDEXPCT', 'X1PAREDEXPCT', 'X1CONTROL', 'X1LOCALE', 'X2DUALLANG']
CATEGORICAL = ['X2SEX', 'X2RACE', 'X1CONTROL', 'X1LOCALE', 'X1PAREDU',
               'X1STUEDEXPCT', 'X1PAREDEXPCT']
CONTROLS = ['X3TGPATOT', 'z_math', *CATEGORICAL, 'lang_minority']
COMPLETE = ['selective_inst', 'ses_quint', *CONTROLS]


def load_raw(path: Path) -> pd.DataFrame:
    return pd.read_stata(path, columns=RAW, convert_categoricals=False,
                         convert_missing=False)


def clean_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return complete-case data and sequential sample counts. IV sample is later."""
    absent = set(RAW) - set(raw.columns)
    if absent:
        raise ValueError(f'Missing required HSLS fields: {sorted(absent)}')
    d = raw[RAW].copy()
    counts = [('raw', len(d))]
    # Exactly the five nonresponse codes in the original do-file.
    for c in RAW[2:]:
        d[c] = pd.to_numeric(d[c], errors='raise').replace([-9,-8,-7,-6,-5], np.nan)
    if d['STU_ID'].isna().any() or d['STU_ID'].duplicated().any():
        raise ValueError('Expected one nonmissing unique STU_ID per row.')
    d[WEIGHT] = pd.to_numeric(d[WEIGHT], errors='raise')
    d['selective_inst'] = np.select([d.X4PS1SELECT.eq(1), d.X4PS1SELECT.isin([2,3,4,5,6])], [1.,0.], default=np.nan)
    # Stata egen std(): sample SD, computed BEFORE sample restrictions.
    math = d.X1TXMTSCOR
    sd = math.std(ddof=1)
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError('Math score standard deviation is invalid.')
    d['z_math'] = (math - math.mean()) / sd
    d['lang_minority'] = np.where(d.X2DUALLANG.notna(), d.X2DUALLANG.isin([2,3]).astype(float), np.nan)
    d['ses_quint'] = d.X2SESQ5
    d = d.loc[np.isfinite(d[WEIGHT]) & d[WEIGHT].gt(0)].copy()
    counts.append(('positive_weight', len(d)))
    counts.append(('observed_selectivity', int(d.selective_inst.notna().sum())))
    d = d.dropna(subset=COMPLETE).copy()
    counts.append(('complete_case', len(d)))
    if d.empty:
        raise ValueError('No observations remain after cleaning.')
    if not d.ses_quint.isin(range(1,6)).all():
        raise ValueError('Unexpected 11th-grade SES code; consult codebook.')
    if not d.X3TGPATOT.between(0,4).all():
        raise ValueError('Unexpected GPA values; consult codebook.')
    for c in CATEGORICAL:
        if not np.equal(d[c], np.floor(d[c])).all():
            raise ValueError(f'Noninteger category in {c}')
        d[c] = d[c].astype(int)
    counts.append(('baseline_ses_available', int(d.X1SESQ5.notna().sum())))
    return d.reset_index(drop=True), pd.DataFrame(counts, columns=['stage','n'])
