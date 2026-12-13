"""Daily ESPN box-score snapshots. Only observed data; no invented player impacts."""
import math, json, os, time, io, unicodedata
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pandas as pd
import requests
from update_data import atomic, norm
ROOT=Path(__file__).resolve().parent
LEAGUES={'nba':'basketball/nba','ncaab':'basketball/mens-college-basketball','nfl':'football/nfl','ncaaf':'football/college-football','nhl':'hockey/nhl'}
FIELDS='offensive_efficiency defensive_efficiency team_rating strength_of_schedule pace epa_offense epa_defense expected_goals_for expected_goals_against player_impact injury_impact lineup_impact roster_change'.split()
def get(league, endpoint, **params):
    for attempt in range(3):
        time.sleep(.25)
        try:
            r=requests.get(f'https://site.api.espn.com/apis/site/v2/sports/{league}/{endpoint}',params=params,timeout=30)
            if r.status_code in (401,403,429):
                raise PermissionError(f'ESPN HTTP {r.status_code}; stopping ESPN requests')
            r.raise_for_status(); return r.json()
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
            if attempt==2:raise
            time.sleep(2**attempt)
def number(x):
    try:
        v=float(str(x).replace(',','')); return v if math.isfinite(v) else None
    except (ValueError,TypeError): return None
def metrics(sport, stats, points):
    stats={**stats, **{norm(k).replace(" ", ""):v for k,v in stats.items()}}
    def val(*keys):
        return next((v for k in keys if (v:=number(stats.get(k, stats.get(norm(k).replace(" ", ""))))) is not None),None)
    if sport in ('nba','ncaab'):
        def attempts(k):
            try:return float(str(stats[k]).split('-')[1])
            except (KeyError,IndexError,ValueError):return None
        fga=attempts('fieldGoalsMade-fieldGoalsAttempted'); fta=attempts('freeThrowsMade-freeThrowsAttempted'); orb=val('offensiveRebounds'); tov=val('totalTurnovers','turnovers')
        if None not in (fga,fta,orb,tov):
            p=fga+.44*fta-orb+tov
            if p>0:return 100*points/p,p
    elif sport in ('nfl','ncaaf'):
        plays=val('totalOffensivePlays','totalPlays','offensivePlays','plays','Total Plays'); yards=val('totalYards','totalOffensiveYards','Total Yards'); ypp=val('yardsPerPlay','yardsPerGamePlay','Yards per Play','yardsPerOffensivePlay','yardsPerPlayAvg','YPP')
        if not plays:
            rush=val('rushingAttempts','Rushing Attempts')
            passing=None
            for key in ('completionAttempts','Comp/Att'):
                raw=stats.get(key,stats.get(norm(key).replace(' ','')))
                if raw is not None:
                    import re
                    match_pair=re.fullmatch(r'\s*(\d+)\s*[-/]\s*(\d+)\s*',str(raw))
                    if match_pair and int(match_pair[1])<=int(match_pair[2]):
                        passing=int(match_pair[2]); break
            if rush is not None and rush>=0 and passing is not None:
                plays=rush+passing
        if not plays and ypp is not None:return ypp,None
        if plays and plays>0 and yards is None and ypp is not None:return ypp,plays
        if plays and plays>0 and yards is not None:return yards/plays,plays
    else:
        shots=val('shotsOnGoal','shots','shotsTotal','totalShots','sog','SOG','shotsOnNet')
        if shots and shots>0:return points/shots,shots
    return None,None

WINDOWS={'nba':21,'nfl':35,'nhl':21,'ncaab':21,'ncaaf':35}
ALIASES={'connecticut':'uconn','massachusetts':'umass','central arkansas':'cent arkansas','cal poly':'cal poly slo','miami oh':'miami ohio','utah hockey club':'utah mammoth','los angeles rams':'los angeles rams'}
EXTRA_ALIASES={
'west florida argonauts':'west florida','pensacola christian pensacola christian':'pensacola christian','la clippers':'los angeles clippers','miami hurricanes':'miami florida','miami redhawks':'miami ohio',
'ole miss':'mississippi','ole miss rebels':'mississippi','nc state':'north carolina state','nc state wolfpack':'north carolina state',
'charlotte':'charlotte u','charlotte 49ers':'charlotte u','app state':'appalachian st','app state mountaineers':'appalachian st',
'ul monroe':'louisiana monroe','ul monroe warhawks':'louisiana monroe','louisiana monroe':'ul monroe',
'utsa':'ut san antonio','utsa roadrunners':'ut san antonio','american university':'american u','american university eagles':'american u',
'nicholls':'nicholls state','nicholls colonels':'nicholls state','mcneese':'mcneese state','mcneese cowboys':'mcneese state',
'ualbany':'albany','ualbany great danes':'albany','iu indianapolis':'iupui','iu indianapolis jaguars':'iupui',
'cal state fullerton':'cs fullerton','ut martin':'tenn martin','seattle u':'seattle','william mary':'william and mary',
'north dakota state':'n dakota state','north dakota state bison':'n dakota state'}
COLLEGE_ALIASES={
'ucf':'central florida','utsa':'tex san antonio','uconn':'connecticut','vcu':'va commonwealth','milwaukee':'wisc milwaukee','green bay':'wisc green bay','purdue fort wayne':'ipfw','uic':'illinois chicago','florida international':'florida intl','saint mary s':'saint marys ca','saint marys':'saint marys ca','saint joseph s':'st joseph s','saint peter s':'st peter s','boston university':'boston','tarleton state':'tarleton','omaha':'nebraska omaha','kansas city':'umkc','uc irvine':'cal irvine','uc riverside':'cal riverside','uc santa barbara':'cal santa barbara','cal state bakersfield':'csu bakersfield','cal state northridge':'cs northridge','unc wilmington':'nc wilmington','unc greensboro':'nc greensboro','unc asheville':'nc asheville','east tennessee state':'east tenn st','middle tennessee':'middle tenn st','south carolina upstate':'usc upstate','south carolina state':'s carolina st','north carolina central':'n carolina cent','north carolina a t':'n carolina at','arkansas pine bluff':'ark pine bluff','southeast missouri state':'se missouri state','northwestern state':'northwestern st','southern illinois':'so illinois','detroit mercy':'detroit','coastal carolina':'coast carolina','lsu new orleans':'new orleans','little rock':'arkansas lr','ut arlington':'tx arlington','ut rio grande valley':'ut rio grande','maryland eastern shore':'md e shore','fairleigh dickinson':'fair dickinson','njit':'n j i t','central connecticut':'central connecticut state','northern arizona':'north arizona','charleston southern':'charl southern','stephen f austin':'sf austin','louisiana':'ul lafayette','louisiana lafayette':'ul lafayette','hawai i':'hawaii','hawaiʻi':'hawaii','st thomas':'st thomas minn','san jose state':'san jose state'}
def clean(s):
    return norm(unicodedata.normalize('NFKD',str(s)).encode('ascii','ignore').decode())
def match(team, teams):
    # Prefer full display name and explicit aliases; never guess from mascot alone.
    for key in ('displayName','location','shortDisplayName'):
        n=clean(team.get(key,''))
        if not n:continue
        target=COLLEGE_ALIASES.get(n,EXTRA_ALIASES.get(n,ALIASES.get(n)))
        if n in teams:return teams[n]
        if target in teams:return teams[target]
        if n=='louisiana' and 'louisiana lafayette' in teams:return teams['louisiana lafayette']
        if key=='displayName':
            mascot=clean(team.get('name',''))
            if mascot and n.endswith(' '+mascot):
                base=n[:-len(mascot)-1]; target=COLLEGE_ALIASES.get(base,EXTRA_ALIASES.get(base,ALIASES.get(base,base)))
                if base in teams:return teams[base]
                if target in teams:return teams[target]
    return None

def collect_espn(sport, root=ROOT, now=None):
    now=now or datetime.now(timezone.utc); league=LEAGUES[sport]
    history=pd.read_csv(root/f'{sport}_betting_data.csv'); teams={clean(t):t for t in sorted(set(history.home_team.dropna())|set(history.away_team.dropna()))}
    idpath=root/'automation_data'/f'{sport}_team_ids.json'; ids=json.loads(idpath.read_text()) if idpath.exists() else {}
    valid=set(teams.values()); ids={k:v for k,v in ids.items() if v in valid}
    alias=root/'team_aliases.json'
    if alias.exists():teams.update({norm(k):v for k,v in json.loads(alias.read_text()).get(sport,{}).items() if v in teams.values()})
    state=root/'automation_data'/f'{sport}_advanced_games.json'; games=json.loads(state.read_text()) if state.exists() else {}
    for offset in range(1,WINDOWS[sport]+1):
        day=(now-timedelta(days=offset)).strftime('%Y%m%d')
        board=get(league,'scoreboard',dates=day,limit=1000,**({'groups':50} if sport=='ncaab' else {'groups':80} if sport=='ncaaf' else {}))
        for event in board.get('events',[]):
            eid=event['id']; comp=event['competitions'][0]
            if not comp['status']['type'].get('completed'):continue
            if eid in games and (sport!='ncaaf' or games[eid].get('metric_version')==5) and len(games[eid]['rows'])==2 and all(r.get('offensive_efficiency') is not None and r.get('defensive_efficiency') is not None for r in games[eid]['rows']):continue
            competitors=comp['competitors']; mapped=[ids.get(str(c['team']['id'])) or match(c['team'],teams) for c in competitors]
            for c,t in zip(competitors,mapped):
                if t:ids[str(c['team']['id'])]=t
            if len(mapped)!=2 or not any(mapped) or mapped[0]==mapped[1]:
                print(sport,'unmatched (not in historical team mapping or ambiguous)', [c['team'].get('displayName') for c in competitors],flush=True); continue
            summary=get(league,'summary',event=eid); boxes={str(b['team']['id']):{k:s.get('displayValue',s.get('value')) for s in b.get('statistics',[]) for k in (s.get('name'),s.get('abbreviation'),s.get('label')) if k} for b in summary.get('boxscore',{}).get('teams',[])}
            scores=[number(c.get('score')) for c in competitors]
            if None in scores:continue
            m=[metrics(sport,boxes.get(str(c['team']['id']),{}),p) for c,p in zip(competitors,scores)]
            games[eid]={'metric_version':5,'observed':now.isoformat(),'date':event['date'],'rows':[dict(Team=mapped[i],offensive_efficiency=m[i][0],defensive_efficiency=m[1-i][0],pace=m[i][1],team_rating=scores[i]-scores[1-i]) for i in range(2) if mapped[i] is not None]}
    if sport=='ncaaf' and 'boxes' in locals():print('ncaaf last boxscore statistic keys:',sorted({k for b in boxes.values() for k in b}),flush=True)
    atomic(idpath,json.dumps(ids,indent=2).encode())
    atomic(state,json.dumps(games,allow_nan=False).encode())
    rows=[]
    cutoff=now-timedelta(days=WINDOWS[sport]+1)
    for g in sorted(games.values(),key=lambda g:g['date']):
        if pd.Timestamp(g['observed'])<=pd.Timestamp(now) and pd.Timestamp(g['date'])>=pd.Timestamp(cutoff):rows.extend(g['rows'])
    if not rows:raise RuntimeError('No matched completed games; check team aliases and provider coverage')
    frame=pd.DataFrame(rows); snapshots=[]
    for team,g in frame.groupby('Team'):
        record={'Team':team,'available_at':now.isoformat(),**dict.fromkeys(FIELDS)}
        for k in ('offensive_efficiency','defensive_efficiency','pace','team_rating'):
            values=pd.to_numeric(g[k].tail(10),errors='coerce').dropna(); record[k]=values.mean() if len(values) else None
        snapshots.append(record)
    path=root/f'{sport}_provider_stats_history.csv'; new=pd.DataFrame(snapshots)
    if not new[['offensive_efficiency','defensive_efficiency']].notna().all(axis=1).any():raise RuntimeError('No complete efficiency records')
    if path.exists():new=pd.concat([pd.read_csv(path),new],ignore_index=True)
    new=new.drop_duplicates(['Team','available_at'],keep='last'); atomic(path,new.to_csv(index=False).encode()); print(sport,len(snapshots),'teams; coverage',pd.DataFrame(snapshots)[FIELDS].notna().sum().to_dict())
def backup(sport, root, now):
    # Authorized provider exports must use the same metric definitions as ESPN.
    url=os.getenv(sport.upper()+'_BACKUP_CSV_URL')
    local=root/'backup_data'/f'{sport}.csv'
    if url:
        if not url.startswith('https://'):raise ValueError('Backup URL must use HTTPS')
        r=requests.get(url,timeout=60); r.raise_for_status(); data=pd.read_csv(io.BytesIO(r.content))
    elif local.exists():data=pd.read_csv(local)
    else:raise RuntimeError('No authorized backup feed configured')
    required=['Team','available_at','offensive_efficiency','defensive_efficiency','pace','team_rating']
    if not set(required)<=set(data):raise ValueError('Backup schema mismatch')
    history=pd.read_csv(root/f'{sport}_betting_data.csv',usecols=['home_team','away_team'])
    teams={clean(t):t for t in sorted(set(history.home_team.dropna())|set(history.away_team.dropna()))}
    data['Team']=data.Team.map(lambda t:teams.get(norm(t)))
    data['available_at']=pd.to_datetime(data.available_at,utc=True,errors='coerce')
    for k in FIELDS:
        data[k]=pd.to_numeric(data[k],errors='coerce') if k in data else None
    data=data.dropna(subset=required)
    data=data[(data.available_at<=pd.Timestamp(now)) & (data.available_at>=pd.Timestamp(now)-pd.Timedelta(days=3)) & (data.pace>0) & (data.offensive_efficiency>=0) & (data.defensive_efficiency>=0)]
    if data.empty:raise ValueError('No fresh compatible backup records')
    data['available_at']=data.available_at.map(lambda t:t.isoformat())
    path=root/f'{sport}_provider_stats_history.csv'
    if path.exists():data=pd.concat([pd.read_csv(path),data],ignore_index=True)
    atomic(path,data[['Team','available_at']+FIELDS].drop_duplicates(['Team','available_at'],keep='last').to_csv(index=False).encode())

def collect(sport, root=ROOT, now=None, skip_espn=False):
    now=now or datetime.now(timezone.utc)
    status={'sport':sport,'checked_at':now.isoformat(),'errors':[]}
    blocked=False
    try:
        if skip_espn:raise PermissionError('ESPN disabled for this run')
        collect_espn(sport,root,now); status['source']='espn'
    except Exception as e:
        blocked=isinstance(e,PermissionError); status['errors'].append(str(e))
        try:backup(sport,root,now); status['source']='backup'
        except Exception as e:
            status['errors'].append(str(e)); status['source']='cached' if (root/f'{sport}_provider_stats_history.csv').exists() else 'unavailable'
    path=root/f'{sport}_provider_stats_history.csv'
    if path.exists():
        dates=pd.to_datetime(pd.read_csv(path,usecols=['available_at']).available_at,utc=True,errors='coerce').dropna()
        if len(dates):status['latest_snapshot']=dates.max().isoformat(); status['age_hours']=(pd.Timestamp(now)-dates.max()).total_seconds()/3600
    atomic(root/'automation_data'/f'{sport}_provider_status.json',json.dumps(status,indent=2).encode())
    print(json.dumps(status),flush=True)
    return status,blocked

if __name__=='__main__':
    failed=[]; blocked=False
    for sport in LEAGUES:
        status,stop=collect(sport,skip_espn=blocked); blocked=blocked or stop
        if status['source'] not in ('espn','backup'):failed.append(sport)
    if failed:raise SystemExit(1)
