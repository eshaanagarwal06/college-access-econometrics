"""Read-only HSLS release audit. Run from the installed college-access repository."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from college_access.data import RAW, WEIGHT, clean_data

ID = 'STU_ID'
DERIVED = ['selective_inst', 'z_math', 'lang_minority', 'ses_quint']
CODES = [-9, -8, -7, -6, -5]
CONTINUOUS = {WEIGHT, 'X1TXMTSCOR', 'X3TGPATOT', 'z_math'}


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def read_release(path):
    # Read selected columns in chunks to avoid holding the full NCES file in RAM.
    with pd.read_stata(path, iterator=True, convert_categoricals=False,
                       convert_missing=False, convert_dates=False) as r:
        labels = r.variable_labels()
        # Stata label-set names may differ from variable names. Capture bindings
        # before column subsetting. Pandas exposes these as reader internals.
        bindings = dict(zip(labels, getattr(r, '_lbllist', getattr(r, 'lbllist', []))))
        value_sets = r.value_labels()
        metadata = {k: {'variable_label': v,
                        'value_labels': {str(code): label for code, label in value_sets.get(bindings.get(k), {}).items()}}
                    for k, v in labels.items()}
        wanted = [c for c in RAW + DERIVED if c in labels]
        chunks = []
        while True:
            try:
                chunks.append(r.read(nrows=500, columns=wanted))
            except StopIteration:
                break
        d = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=wanted)
    if ID not in d or d[ID].isna().any() or d[ID].duplicated().any():
        raise ValueError(f'{path.name}: missing or duplicate student IDs; cannot safely join')
    return d.set_index(ID, drop=False), metadata


def compare(a, b, fields, stage):
    common = a.index.intersection(b.index)
    result = []
    for c in fields:
        row = {'stage': stage, 'variable': c, 'matched_students': len(common),
               'old_present': c in a, 'new_present': c in b}
        if c in a and c in b:
            x = pd.to_numeric(a.loc[common, c], errors='raise').to_numpy(float)
            y = pd.to_numeric(b.loc[common, c], errors='raise').to_numpy(float)
            both = np.isfinite(x) & np.isfinite(y)
            missing_mismatch = np.isnan(x) ^ np.isnan(y)
            exact = (x == y) | (np.isnan(x) & np.isnan(y))
            # Tolerance is diagnostic only, to separate storage precision from
            # substantial differences. It never changes observations or weights.
            close = np.isclose(x, y, rtol=1e-6, atol=1e-7, equal_nan=True) if c in CONTINUOUS else exact
            diff = y[both] - x[both]
            row.update(old_missing=int(np.isnan(x).sum()), new_missing=int(np.isnan(y).sum()),
                       missing_mismatch=int(missing_mismatch.sum()),
                       exact_mismatch=int((~exact).sum()),
                       beyond_tolerance=int((~close).sum()),
                       old_mean=float(x[both].mean()) if both.any() else np.nan,
                       new_mean=float(y[both].mean()) if both.any() else np.nan,
                       max_absolute_difference=float(np.abs(diff).max()) if len(diff) else np.nan,
                       mean_absolute_difference=float(np.abs(diff).mean()) if len(diff) else np.nan)
        result.append(row)
    return result


def overlap(a, b):
    return {'old_n':len(a), 'new_n':len(b), 'matched_n':len(a.index.intersection(b.index)),
            'old_only_n':len(a.index.difference(b.index)), 'new_only_n':len(b.index.difference(a.index))}


def audit(old_path, new_path, out):
    if old_path.resolve() == new_path.resolve():
        raise ValueError('Supply two distinct source files.')
    out.mkdir(parents=True, exist_ok=False)  # never overwrite a previous audit
    old, om = read_release(old_path)
    new, nm = read_release(new_path)
    report = {'status':'not_verified', 'old_file':old_path.name, 'new_file':new_path.name,
              'old_sha256':sha256(old_path), 'new_sha256':sha256(new_path),
              'old_expected_n':9334, 'old_n_matches_paper':len(old)==9334,
              'old_vs_new_raw_ids':overlap(old,new),
              'missing_new_required_fields':sorted(set(RAW)-set(new.columns)),
              'missing_old_fields':sorted(set(RAW+DERIVED[:-1])-set(old.columns)),
              'old_variable_count':len(om),'new_variable_count':len(nm),
              'metadata_note':'Old labels may have been edited by the original cleaning script. New-only fields are relative to the cleaned subset, not the unavailable historical raw release.'}
    if 'ses_quint' not in old and 'X2SESQ5' in old:
        old['ses_quint'] = old['X2SESQ5']
    fields = RAW[1:] + DERIVED
    # Compare raw numerical codes after only the historical missing-code recode.
    new_recode = new.copy()
    for c in RAW[2:]:
        if c in new_recode:
            new_recode[c] = new_recode[c].replace(CODES, np.nan)
    rows = compare(old,new_recode,RAW[1:], 'historical_ids_vs_new_before_selection')
    # Catalog metadata, not student records.
    (out/'metadata.json').write_text(json.dumps({'old':om,'new':nm},indent=2,default=str),encoding='utf-8')
    if not report['missing_new_required_fields']:
        try:
            candidate, flow = clean_data(new.reset_index(drop=True))
        except Exception as exc:
            report['candidate_cleaning_error'] = str(exc)
        else:
            candidate = candidate.set_index(ID,drop=False)
            report['old_vs_new_clean_ids'] = overlap(old,candidate)
            flow.to_csv(out/'candidate_sample_flow.csv',index=False)
            rows.extend(compare(old,candidate,fields,'matched_cleaned_samples'))
            # Diagnostic for changed normalization; do not recompute old z_math.
            for name,d in [('old',old),('new_clean',candidate)]:
                if WEIGHT in d:
                    w = pd.to_numeric(d[WEIGHT],errors='raise')
                    report[name+'_weight_sum'] = float(w.sum())
            report['candidate_n_matches_paper'] = len(candidate)==9334
    pd.DataFrame(rows).to_csv(out/'variable_comparison.csv',index=False)
    (out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old',type=Path,required=True)
    p.add_argument('--new',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True,help='New output directory')
    args = p.parse_args()
    audit(args.old,args.new,args.out)
