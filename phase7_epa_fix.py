#!/usr/bin/env python3
"""Checkpointed football EPA (NFL) and optional CFBD PPA (college proxy)."""
import argparse, os, json, re, shutil, zipfile
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import requests
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'automation_data'/'phase7_epa'
FIELDS=['epa_offense','epa_defense']
NFL=dict(zip('ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC LA LAC LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS'.split(), 'arizona_cardinals atlanta_falcons baltimore_ravens buffalo_bills carolina_panthers chicago_bears cincinnati_bengals cleveland_browns dallas_cowboys denver_broncos detroit_lions green_bay_packers houston_texans indianapolis_colts jacksonville_jaguars kansas_city_chiefs los_angeles_rams los_angeles_chargers las_vegas_raiders miami_dolphins minnesota_vikings new_england_patriots new_orleans_saints new_york_giants new_york_jets philadelphia_eagles pittsburgh_steelers seattle_seahawks san_francisco_49ers tampa_bay_buccaneers tennessee_titans washington_commanders'.split()))
NFL.update({'STL':'los_angeles_rams','LAR':'los_angeles_rams','SD':'los_angeles_chargers','OAK':'las_vegas_raiders','JAC':'jacksonville_jaguars','WSH':'washington_commanders'})
def norm(x):
    s=re.sub('[^a-z0-9]+','_',str(x).lower()).strip('_')
    return {'st_louis_rams':'los_angeles_rams','saint_louis_rams':'los_angeles_rams','san_diego_chargers':'los_angeles_chargers','oakland_raiders':'las_vegas_raiders','washington_redskins':'washington_commanders','washington_football_team':'washington_commanders'}.get(s,s)
def atomic(df,p):
    t=p.with_suffix('.tmp'); df.to_csv(t,index=False); os.replace(t,p)
def api(path,year):
    r=requests.get('https://api.collegefootballdata.com/'+path,params={'year':year},headers={'Authorization':'Bearer '+os.environ['CFBD_API_KEY']},timeout=90); r.raise_for_status(); return r.json()
def nfl(year):
    url=f'https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{year}.parquet'
    d=pd.read_parquet(url,columns=['game_id','game_date','posteam','defteam','epa','play_type'])
    d=d[d.play_type.isin(['pass','run'])].dropna(subset=['epa','posteam','defteam','game_date']); d=d[d.posteam.isin(NFL)&d.defteam.isin(NFL)]
    d['off']=d.posteam.map(NFL); d['def']=d.defteam.map(NFL)
    a=d.groupby(['game_id','game_date','off','def'],as_index=False).epa.mean()
    return a.rename(columns={'game_date':'date','off':'team','def':'opponent','epa':'value'})[['game_id','date','team','opponent','value']]
def college(year):
    games=api('games',year); ppa=api('ppa/games',year)
    lookup={str(g['id']):g for g in games if g.get('completed') is True}
    rows=[]
    for p in ppa:
        gid=str(p.get('gameId',p.get('game_id'))); g=lookup.get(gid)
        if not g: continue
        team=norm(p.get('team')); opp=norm(p.get('opponent'))
        if {team,opp}!={norm(g.get('homeTeam',g.get('home_team'))),norm(g.get('awayTeam',g.get('away_team')))}: continue
        value=(p.get('offense') or {}).get('overall'); date=g.get('startDate',g.get('start_date'))
        if value is not None and date: rows.append((gid,date,team,opp,value))
    return pd.DataFrame(rows,columns=['game_id','date','team','opponent','value'])
def features(d):
    d=d.copy(); d['date']=pd.to_datetime(d.date,utc=True,errors='coerce').dt.normalize(); d['value']=pd.to_numeric(d.value,errors='coerce'); d=d.dropna(subset=['date','value']); d=d[np.isfinite(d.value)]
    if d.duplicated(['game_id','team']).any(): raise ValueError('Duplicate provider game/team keys')
    # Only paired team records; defense is opponent offensive EPA allowed (lower is better).
    b=d.merge(d[['game_id','team','opponent','value']],left_on=['game_id','team','opponent'],right_on=['game_id','opponent','team'],suffixes=('','_opp'),validate='one_to_one')
    b=b[['date','team','value','value_opp']].rename(columns={'value':FIELDS[0],'value_opp':FIELDS[1]})
    b=b.groupby(['team','date'],as_index=False)[FIELDS].mean().sort_values(['team','date'])
    b[FIELDS]=b.groupby('team')[FIELDS].transform(lambda x:x.rolling(10,min_periods=3).mean())
    # Conservative two-day embargo; never use same-day or previous-day results.
    b['ready']=b.date+pd.Timedelta(days=2); return b

def enrich(frame,b):
    out=frame.copy(); dates=pd.to_datetime(out.available_at,utc=True,errors='coerce'); keys=out.Team.map(norm)
    for team,idx in keys.groupby(keys).groups.items():
        right=b[b.team==team][['ready']+FIELDS].sort_values('ready'); left=pd.DataFrame({'stamp':dates.loc[idx],'idx':idx}).dropna().sort_values('stamp')
        if right.empty or left.empty: continue
        m=pd.merge_asof(left,right,left_on='stamp',right_on='ready',direction='backward',tolerance=pd.Timedelta(days=35)).set_index('idx')
        for f in FIELDS:
            valid=m[f].notna(); out.loc[m.index[valid],f]=m.loc[valid,f]
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('--sport',choices=['nfl','ncaaf'],required=True); p.add_argument('--apply',action='store_true'); p.add_argument('--allow-college-ppa',action='store_true'); p.add_argument('--refresh-current',action='store_true'); p.add_argument('--start',type=int,default=2007); p.add_argument('--end',type=int,default=datetime.now(timezone.utc).year); a=p.parse_args()
    if a.sport=='ncaaf' and not a.allow_college_ppa: p.error('CFBD PPA is a proxy, not identical to NFL EPA; explicit --allow-college-ppa required')
    CACHE.mkdir(parents=True,exist_ok=True); report={'sport':a.sport,'metric':'NFL EPA per pass/run' if a.sport=='nfl' else 'CFBD PPA per play proxy','seasons':{},'files':{},'apply':a.apply}; frames=[]
    for year in range(a.start,a.end+1):
        path=CACHE/f'{a.sport}_{year}.csv'
        try:
            if not path.exists() or (a.refresh_current and year==a.end):
                d=(nfl if a.sport=='nfl' else college)(year)
                if d.empty: raise ValueError('No usable provider records')
                atomic(d,path)
            d=pd.read_csv(path); frames.append(d); report['seasons'][year]=len(d); print(year,len(d),flush=True)
        except Exception as e:
            report['seasons'][year]=type(e).__name__; print(year,type(e).__name__,flush=True)
    if frames:
        b=features(pd.concat(frames,ignore_index=True))
        for suffix in ['reconstructed','history']:
            path=ROOT/f'{a.sport}_provider_stats_{suffix}.csv'; d=pd.read_csv(path); out=enrich(d,b)
            report['files'][path.name]={'rows':len(d),'before':d[FIELDS].notna().sum().to_dict(),'after':out[FIELDS].notna().sum().to_dict()}
            if a.apply:
                backup=path.with_name(path.name+'.pre_epa.bak');
                if not backup.exists(): shutil.copy2(path,backup)
                atomic(out,path)
    report['status']='partial_or_failed' if not frames or any(isinstance(v,str) for v in report['seasons'].values()) else 'collected'
    with zipfile.ZipFile(ROOT/f'phase7_epa_{a.sport}_report.zip','w',zipfile.ZIP_DEFLATED) as z: z.writestr('report.json',json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
