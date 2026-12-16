"""Rebuild colliding college team snapshots from matched game caches. Dry run by default."""
import argparse, json, re, shutil, zipfile
from pathlib import Path
from collections import defaultdict
import pandas as pd
import numpy as np

def key(s):
    return re.sub(r'[^a-z0-9]+',' ',re.sub(r'\s+NCAA\s*$','',str(s).replace('*',''),flags=re.I).lower()).strip()

def repair(root,sport,apply):
    from backfill_advanced import existing_signature, snapshots, METRIC_FIELDS
    from phase7_sos_fix import calculate
    p=root/f'{sport}_provider_stats_reconstructed.csv'
    d=pd.read_csv(p); d['_key']=d.Team.map(key); d['_stamp']=pd.to_datetime(d.available_at,format='mixed',utc=True)
    dup=d.duplicated(['_key','_stamp'],False); affected=set(d.loc[dup,'_key'])
    g=pd.read_csv(root/'phase4_clean_history'/f'{sport}_betting_data.csv',usecols=['date','home_team','away_team','home_score','away_score']).dropna().drop_duplicates()
    g.date=pd.to_datetime(g.date,utc=True).dt.normalize()
    expected=defaultdict(set)
    for r in g.itertuples(index=False): expected[r.date].add((r.home_team,r.away_team,float(r.home_score),float(r.away_score)))
    games=[]; ids=defaultdict(set); seen=set(); signatures=set()
    for f in sorted((root/'automation_data/historical_boxscores'/sport).glob('*.json')):
        day=pd.to_datetime(f.stem,format='%Y%m%d',utc=True)
        for game in json.loads(f.read_text()):
            sig=existing_signature(game,expected[day]); eid=str(game['id'])
            if sig is None or eid in seen or (day,sig) in signatures: continue
            seen.add(eid); signatures.add((day,sig))
            rows=[]
            for i,r in enumerate(game['rows']):
                k=key(r['Team'])
                if k not in affected: continue
                teamids=game.get('team_ids',[])
                if len(teamids)==2 and not eid.startswith('cfbd:'): ids[k].add(str(teamids[i]))
                rows.append(dict(r,Team=k))
            if rows: games.append(dict(game,rows=rows))
    ambiguous={k:sorted(v) for k,v in ids.items() if len(v)>1}
    if ambiguous: raise ValueError(f'Multiple provider IDs; manual review required: {ambiguous}')
    old=d[d._key.isin(affected)].copy(); dates=sorted(old._stamp.unique()+pd.Timedelta(days=1))
    fresh=snapshots(games,dates,sport); fresh['_key']=fresh.Team; fresh['_stamp']=pd.to_datetime(fresh.available_at,format='mixed',utc=True)
    keys=['_key','_stamp']; oldcols=[c for c in d if c not in ['Team','available_at',*keys]]
    # Preserve non-core values only where sources agree; recompute SOS separately.
    grouped=old.groupby(keys); merged=grouped[oldcols].first().mask(grouped[oldcols].nunique()>1).reset_index()
    rebuilt=merged.merge(fresh[keys+list(METRIC_FIELDS)],on=keys,how='left',suffixes=('','_new'),validate='one_to_one')
    for c in METRIC_FIELDS: rebuilt[c]=rebuilt.pop(c+'_new')
    rebuilt['Team']=rebuilt._key; rebuilt['available_at']=rebuilt._stamp.map(lambda x:x.isoformat())
    g.home_team=g.home_team.map(key); g.away_team=g.away_team.map(key)
    rebuilt['strength_of_schedule']=calculate(g,rebuilt)
    out=pd.concat([d[~d._key.isin(affected)],rebuilt],ignore_index=True)[pandas_columns(d)]
    check=out.assign(_key=out.Team.map(key),_stamp=pd.to_datetime(out.available_at,format='mixed',utc=True))
    assert not check.duplicated(keys).any()
    report={'affected_teams':sorted(affected),'rows_before':len(d),'rows_after':len(out),'duplicate_rows_before':int(dup.sum()),'duplicate_rows_after':0,'matched_cache_games':len(seen),'affected_cache_games':len(games),'core_nonmissing_before':{c:int(old[c].notna().sum()) for c in METRIC_FIELDS},'core_nonmissing_after':{c:int(rebuilt[c].notna().sum()) for c in METRIC_FIELDS},'applied':apply}
    if apply:
        backup=p.with_suffix('.csv.pre_identity');
        if not backup.exists(): shutil.copy2(p,backup)
        tmp=p.with_suffix('.identity.tmp'); out.to_csv(tmp,index=False); tmp.replace(p)
    return report

def pandas_columns(d): return [c for c in d if c not in ['_key','_stamp']]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent); p.add_argument('--apply',action='store_true'); a=p.parse_args(); report={}
    import sys; sys.path.insert(0,str(a.root))
    for s in ('ncaaf','ncaab'):
        try: report[s]=repair(a.root,s,a.apply)
        except Exception as e: report[s]={'error':str(e)}
        print(s,report[s],flush=True)
    with zipfile.ZipFile(a.root/'phase7_identity_report.zip','w',zipfile.ZIP_DEFLATED) as z: z.writestr('summary.json',json.dumps(report,indent=2))
    if any('error' in r for r in report.values()): raise SystemExit(1)
if __name__=='__main__': main()
