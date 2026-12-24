#!/usr/bin/env python3
"""Capacity screening of the 124 MATR cells (Section S8.4, Table S25 Panel C).

Writes one row per cell and batch quantiles of the first, last, and smallest finite
discharge capacity. Needs the raw MATR files.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def main() -> int:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',required=True,type=Path)
    ap.add_argument('--matr',required=True,type=Path)
    ap.add_argument('--out-dir',type=Path,default=None)
    ap.add_argument('--nominal-capacity-Ah',type=float,default=1.1)
    a=ap.parse_args()
    root=a.root.resolve(); out=(a.out_dir or root/'results'/'matr_capacity_screening').resolve()
    out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(root/'code'/'src'))
    import sensitivity_common as c
    data, *_ = c.load_primary_data(root,a.matr.resolve())
    endpoint={r['unit_id']:r for r in data.endpoint_rows}
    rows=[]
    thresholds={'78pct':.78*a.nominal_capacity_Ah,'80pct':.80*a.nominal_capacity_Ah,'82pct':.82*a.nominal_capacity_Ah}
    for uid,batch in zip(data.ids,data.batches):
        cell=data.cells_by_id[uid]
        q=np.asarray(cell.arrays.get('QDischarge',[]),float).ravel()
        idx=np.flatnonzero(np.isfinite(q))
        if not len(idx):
            first=last=minimum=np.nan; first_record=last_record=-1
        else:
            first_record=int(idx[0]+1); last_record=int(idx[-1]+1)
            first=float(q[idx[0]]); last=float(q[idx[-1]]); minimum=float(np.nanmin(q[idx]))
        er=endpoint[uid]
        row=dict(unit_id=uid,batch=batch,n_finite_capacity_records=int(len(idx)),
                 first_finite_record=first_record,last_finite_record=last_record,
                 first_capacity_Ah=first,last_capacity_Ah=last,min_capacity_Ah=minimum,
                 nominal_capacity_Ah=float(a.nominal_capacity_Ah),
                 first_capacity_fraction_nominal=first/a.nominal_capacity_Ah if np.isfinite(first) else np.nan,
                 last_capacity_fraction_nominal=last/a.nominal_capacity_Ah if np.isfinite(last) else np.nan,
                 min_capacity_fraction_nominal=minimum/a.nominal_capacity_Ah if np.isfinite(minimum) else np.nan,
                 reconstructed_lifetime=float(er['author_reconstructed_lifetime']),
                 endpoint_source=er.get('endpoint_source',''),
                 official_cycle_record_count=er.get('official_cycle_record_count',''))
        for name,thr in thresholds.items():
            crossing=np.flatnonzero(np.isfinite(q)&(q < thr))
            row[f'first_below_{name}_record']=int(crossing[0]+1) if len(crossing) else np.nan
            row[f'first_record_at_or_below_{name}']=bool(np.isfinite(first) and first <= thr)
            row[f'ever_below_{name}']=bool(len(crossing))
        rows.append(row)
    df=pd.DataFrame(rows).sort_values(['batch','unit_id'])
    df.to_csv(out/'capacity_unit_audit.csv',index=False)
    summary=[]
    metrics=['first_capacity_Ah','last_capacity_Ah','min_capacity_Ah','first_capacity_fraction_nominal','last_capacity_fraction_nominal','min_capacity_fraction_nominal']
    for batch,g in df.groupby('batch'):
        rec={'batch':batch,'n_units':len(g),'nominal_capacity_Ah':float(a.nominal_capacity_Ah)}
        for m in metrics:
            vals=g[m].dropna().to_numpy(float)
            for qn,qv in [('min',0),('p05',.05),('p25',.25),('median',.5),('p75',.75),('p95',.95),('max',1)]:
                rec[f'{m}_{qn}']=float(np.quantile(vals,qv)) if len(vals) else np.nan
        for name in thresholds:
            rec[f'n_first_at_or_below_{name}']=int(g[f'first_record_at_or_below_{name}'].sum())
            rec[f'n_ever_below_{name}']=int(g[f'ever_below_{name}'].sum())
        rec['endpoint_sources']='; '.join(f'{k}:{v}' for k,v in g.endpoint_source.value_counts().items())
        summary.append(rec)
    pd.DataFrame(summary).to_csv(out/'capacity_batch_summary.csv',index=False)
    pd.DataFrame([{'nominal_capacity_Ah':a.nominal_capacity_Ah,
                   'source_status':'analysis parameter; verify against public dataset documentation and batch metadata',
                   'threshold_78_Ah':thresholds['78pct'],'threshold_80_Ah':thresholds['80pct'],'threshold_82_Ah':thresholds['82pct']}]).to_csv(out/'nominal_capacity_audit.csv',index=False)
    print(f'wrote {out}')
    return 0

if __name__=='__main__':
    raise SystemExit(main())
