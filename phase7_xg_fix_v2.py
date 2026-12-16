"""Import MoneyPuck team game xG, with conservative two-day availability lag."""
import argparse, io, json, shutil, zipfile, time
from pathlib import Path
import pandas as pd
import requests
ROOT=Path(__file__).resolve().parent
TEAMS=dict(zip('ANA ARI BOS BUF CAR CBJ CGY CHI COL DAL DET EDM FLA LAK MIN MTL NJD NSH NYI NYR OTT PHI PIT SEA SJS STL TBL TOR UTA VAN VGK WPG WSH'.split(), 'anaheim_ducks arizona_coyotes boston_bruins buffalo_sabres carolina_hurricanes columbus_blue_jackets calgary_flames chicago_blackhawks colorado_avalanche dallas_stars detroit_red_wings edmonton_oilers florida_panthers los_angeles_kings minnesota_wild montreal_canadiens new_jersey_devils nashville_predators new_york_islanders new_york_rangers ottawa_senators philadelphia_flyers pittsburgh_penguins seattle_kraken san_jose_sharks st_louis_blues tampa_bay_lightning toronto_maple_leafs utah_mammoth vancouver_canucks vegas_golden_knights winnipeg_jets washington_capitals'.split()))
TEAMS.update({'ATL':'atlanta_thrashers','L.A':TEAMS['LAK'],'N.J':TEAMS['NJD'],'S.J':TEAMS['SJS'],'T.B':TEAMS['TBL']})
TEAMS.update(LA=TEAMS['LAK'],NJ=TEAMS['NJD'],SJ=TEAMS['SJS'],TB=TEAMS['TBL'],VEG=TEAMS['VGK'],WAS=TEAMS['WSH'])
FIELDS=['expected_goals_for','expected_goals_against']
def norm(s):
 import unicodedata,re
 s=unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode().lower()
 s=re.sub('[^a-z0-9]+','_',s).strip('_')
 return {'utah_hockey_club':'utah_mammoth','st_louis_blues':'st_louis_blues'}.get(s,s)
def read_archive(raw):
 if raw.lstrip().lower().startswith((b'<',b'<!doctype')):
  raise ValueError('MoneyPuck returned HTML instead of CSV')
 d=pd.read_csv(io.BytesIO(raw),usecols=['team','gameId','gameDate','situation','xGoalsFor','xGoalsAgainst'])
 if prepare(d).empty: raise ValueError('No valid MoneyPuck game rows')
 return d

def prepare(d):
 d=d.loc[d.situation.eq('all'),['team','gameId','gameDate','xGoalsFor','xGoalsAgainst']].copy()
 d['team']=d.team.map(TEAMS);d['date']=pd.to_datetime(d.gameDate.astype(str),format='%Y%m%d',errors='coerce',utc=True)
 for c in ['xGoalsFor','xGoalsAgainst']: d[c]=pd.to_numeric(d[c],errors='coerce')
 d=d.dropna(subset=['team','date','xGoalsFor','xGoalsAgainst']);d=d[(d.xGoalsFor>=0)&(d.xGoalsAgainst>=0)].drop_duplicates()
 d=d[~d.duplicated(['team','gameId'],keep=False)]
 return d

def populate(s,g):
 s=s.copy(); dates=pd.to_datetime(s.available_at,format='mixed',utc=True,errors='coerce'); names=s.Team.map(norm)
 for c in FIELDS:
  if c not in s:s[c]=float('nan')
 for team, t in g.groupby('team'):
  t=t.sort_values('date'); t=t.assign(available=t.date+pd.Timedelta(days=2))
  t[FIELDS]=t[['xGoalsFor','xGoalsAgainst']].rolling(10,min_periods=3).mean().to_numpy()
  ix=s.index[(names==team)&dates.notna()]; left=pd.DataFrame({'available':dates.loc[ix],'idx':ix}).sort_values('available')
  if left.empty:continue
  m=pd.merge_asof(left,t[['available',*FIELDS]],on='available',direction='backward',tolerance=pd.Timedelta(days=35)).set_index('idx')
  for c in FIELDS:
   v=m[c].dropna();s.loc[v.index,c]=v
 return s

def main():
 p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');a=p.parse_args();cache=ROOT/'automation_data'/'moneypuck_team_games';cache.mkdir(parents=True,exist_ok=True)
 files=[ROOT/f'nhl_provider_stats_{x}.csv' for x in ['reconstructed','history']]; frames=[pd.read_csv(f) for f in files]; years=pd.concat([pd.to_datetime(s.available_at,format='mixed',utc=True,errors='coerce') for s in frames]).dt.year.dropna(); report={'apply':a.apply,'seasons':{},'files':{},'metric':'MoneyPuck all-situations xG per game, rolling 10, minimum 3'}; games=[]
 # Game-level archive, not season aggregates.
 f=cache/'all_teams_verified.csv'
 try:
  if not f.exists() or time.time()-f.stat().st_mtime>10800:
   r=requests.get('https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv',timeout=90);r.raise_for_status();d=read_archive(r.content);tmp=f.with_suffix('.tmp');tmp.write_bytes(r.content);tmp.replace(f)
  g=prepare(read_archive(f.read_bytes()));assert not g.empty,'No verified game-level rows';report['game_team_rows']=len(g)
  for path,s in zip(files,frames):
   out=populate(s,g);report['files'][path.name]={'rows':len(s),'before':{c:int(s[c].notna().sum()) if c in s else 0 for c in FIELDS},'after':{c:int(out[c].notna().sum()) for c in FIELDS}}
   if a.apply:
    backup=path.with_suffix('.csv.pre_xg');
    if not backup.exists():shutil.copy2(path,backup)
    tmp=path.with_suffix('.tmp');out.to_csv(tmp,index=False);tmp.replace(path)
  report['status']='collected'
  report['source']='MoneyPuck.com'
  report['game_date_min']=str(g.date.min());report['game_date_max']=str(g.date.max())
 except Exception as e:report['status']='failed';report['error']=str(e)
 finally:
  with zipfile.ZipFile(ROOT/'phase7_xg_report.zip','w',zipfile.ZIP_DEFLATED) as z:z.writestr('report.json',json.dumps(report,indent=2))
  print(json.dumps(report,indent=2))
 if report['status']=='failed':raise SystemExit(1)
if __name__=='__main__':main()
