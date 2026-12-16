"""Read-only audit of normalized team/timestamp collisions in provider data."""
import argparse,json,zipfile,re
from pathlib import Path
import pandas as pd
import numpy as np
SPORTS=('nfl','nhl','ncaaf','ncaab','nba')
def audit(root,sport):
    paths=[root/f'{sport}_provider_stats_{kind}.csv' for kind in ('reconstructed','history')]
    frames=[]
    for p in paths:
        if p.exists():
            d=pd.read_csv(p); d['_source']=p.name; frames.append(d)
    if not frames: raise FileNotFoundError(str(paths))
    d=pd.concat(frames,ignore_index=True).dropna(subset=['Team'])
    d['_team']=d.Team.astype(str).str.replace('*','',regex=False).str.replace(r'\s+NCAA\s*$','',regex=True,flags=re.I).str.lower().str.replace(r'[^a-z0-9]+',' ',regex=True).str.strip()
    d['_date']=pd.to_datetime(d.available_at,format='mixed',utc=True,errors='raise'); d=d[d._team!='']
    keys=['_team','_date']; cols=[c for c in d if c not in ['Team','available_at','_source',*keys]]
    repeated=d.loc[d.duplicated(keys,keep=False)].copy()
    repeated[cols]=repeated[cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    counts=repeated.groupby(keys)[cols].nunique(dropna=True)
    bad=counts.stack(); bad=bad[bad>1]
    rows=[]
    for (team,date,field),n in bad.items():
        subset=repeated[(repeated._team==team)&(repeated._date==date)]
        rows.append({'normalized_team':team,'timestamp':str(date),'field':field,'distinct_values':int(n),'records':json.dumps(subset[['Team','_source',field]].fillna('').to_dict('records'))})
    return {'sources':[p.name for p in paths if p.exists()],'rows':len(d),'duplicate_rows':len(repeated),'conflicting_values':len(rows)},pd.DataFrame(rows,columns=['normalized_team','timestamp','field','distinct_values','records'])
def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent); a=p.parse_args(); report={}
    with zipfile.ZipFile(a.root/'phase7_conflict_report.zip','w',zipfile.ZIP_DEFLATED) as z:
        for s in SPORTS:
            try:
                report[s],rows=audit(a.root,s); z.writestr(s+'_conflicts.csv',rows.to_csv(index=False))
            except Exception as e: report[s]={'error':str(e)}
            print(s,report[s],flush=True)
        z.writestr('summary.json',json.dumps(report,indent=2))
if __name__=='__main__': main()
