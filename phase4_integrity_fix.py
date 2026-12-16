"""Offline integrity repair: preserve originals, quarantine conflicting orientations.
No network requests; never invent missing box-score statistics.
"""
import argparse, csv, json, os, zipfile, hashlib
from pathlib import Path
from collections import defaultdict
import pandas as pd
SPORTS=('nfl','nhl','ncaaf','ncaab','nba')

def repair(root, out):
    out.mkdir(parents=True,exist_ok=True)
    reports={}
    for sport in SPORTS:
        src=root/f'{sport}_betting_data.csv'
        d=pd.read_csv(src,low_memory=False)
        dates=pd.to_datetime(d.date,utc=True,errors='coerce').dt.normalize()
        scores=d[['home_score','away_score']].apply(pd.to_numeric,errors='coerce')
        groups=defaultdict(list); reasons={}
        for i,(day,h,a,hs,aws) in enumerate(zip(dates,d.home_team,d.away_team,scores.home_score,scores.away_score)):
            if pd.isna(day) or pd.isna(h) or pd.isna(a) or pd.isna(hs) or pd.isna(aws) or hs<0 or aws<0 or h==a:
                reasons[i]='invalid_identity_or_score'; continue
            groups[(day,tuple(sorted((str(h),str(a)))))].append(i)
        for indices in groups.values():
            if len(indices)<2: continue
            # Only collapse completely identical rows. Different orientations,
            # scores or odds require evidence; never select one arbitrarily.
            if len(d.iloc[indices].drop_duplicates())==1:
                for i in indices[1:]: reasons[i]='identical_duplicate'
            else:
                for i in indices: reasons[i]='conflicting_same_day_matchup_review'
        keep=d.drop(index=list(reasons)); excluded=d.loc[sorted(reasons)].copy()
        excluded.insert(0,'original_row',excluded.index)
        excluded.insert(1,'integrity_reason',[reasons[i] for i in excluded.index])
        for frame,path in ((keep,out/src.name),(excluded,out/f'{sport}_quarantine.csv')):
            tmp=path.with_suffix('.tmp'); frame.to_csv(tmp,index=False); os.replace(tmp,path)
        assert len(keep)+len(excluded)==len(d)
        reports[sport]={'input_rows':len(d),'training_rows':len(keep),'quarantined_rows':len(excluded),'reasons':dict(pd.Series(list(reasons.values()),dtype=str).value_counts()),'original_sha256':hashlib.sha256(src.read_bytes()).hexdigest()}
        print(sport,reports[sport],flush=True)
    report=out/'integrity_report.json'; report.write_text(json.dumps(reports,indent=2,default=int))
    archive=root/'phase4_integrity_report.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(report,report.name)
        for p in out.glob('*_quarantine.csv'): z.write(p,p.name)
    print('Report:',archive)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent); p.add_argument('--output',type=Path); a=p.parse_args(); repair(a.root,a.output or a.root/'phase4_clean_history')
