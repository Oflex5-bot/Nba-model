"""Add lagged opponent win-rate SOS to existing historical provider snapshots."""
import argparse, json, shutil, zipfile
from pathlib import Path
from collections import defaultdict, deque
import pandas as pd
SPORTS=('nfl','nhl','ncaaf','ncaab','nba')
def calculate(games, snapshots):
    g=games[['date','home_team','away_team','home_score','away_score']].copy()
    g['date']=pd.to_datetime(g.date,utc=True).dt.normalize()
    g=g.drop_duplicates().sort_values('date')
    for c in ['home_score','away_score']: g[c]=pd.to_numeric(g[c],errors='raise')
    g=g.dropna()
    history=defaultdict(lambda:deque(maxlen=10)); opponents=defaultdict(lambda:deque(maxlen=10)); values={}
    days=iter(g.groupby('date',sort=True)); pending=next(days,None)
    stamps=pd.to_datetime(snapshots.available_at,utc=True).dt.normalize()
    for day in sorted(stamps.unique()):
        # Conservative lag: exclude snapshot day and previous calendar day.
        while pending is not None and pending[0]<day-pd.Timedelta(days=1):
            for r in pending[1].itertuples(index=False):
                h,a=r.home_team,r.away_team
                for team,opp in [(h,a),(a,h)]:
                    if len(history[opp])>=5: opponents[team].append(sum(history[opp])/len(history[opp]))
            for r in pending[1].itertuples(index=False):
                w=1. if r.home_score>r.away_score else 0. if r.home_score<r.away_score else .5
                history[r.home_team].append(w); history[r.away_team].append(1-w)
            pending=next(days,None)
        values[day]={t:sum(v)/len(v) for t,v in opponents.items() if len(v)>=5}
    return pd.Series([values[d].get(t,float('nan')) for d,t in zip(stamps,snapshots.Team)],index=snapshots.index)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent); p.add_argument('--apply',action='store_true'); a=p.parse_args(); root=a.root; report={}
    for s in SPORTS:
        path=root/f'{s}_provider_stats_reconstructed.csv'; g=pd.read_csv(root/'phase4_clean_history'/f'{s}_betting_data.csv',usecols=['date','home_team','away_team','home_score','away_score']); d=pd.read_csv(path); old=d.strength_of_schedule.notna(); new=calculate(g,d); d['strength_of_schedule']=d.strength_of_schedule.fillna(new); report[s]={'rows':len(d),'before':int(old.sum()),'after':int(d.strength_of_schedule.notna().sum()),'added':int((~old & d.strength_of_schedule.notna()).sum()),'applied':a.apply}; print(s,report[s],flush=True)
        if a.apply:
            backup=path.with_suffix('.csv.pre_sos');
            if not backup.exists(): shutil.copy2(path,backup)
            tmp=path.with_suffix('.tmp'); d.to_csv(tmp,index=False); tmp.replace(path)
    with zipfile.ZipFile(root/'phase7_sos_report.zip','w',zipfile.ZIP_DEFLATED) as z: z.writestr('sos_report.json',json.dumps(report,indent=2))
if __name__=='__main__': main()
