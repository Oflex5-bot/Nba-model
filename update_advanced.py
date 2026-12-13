"""Daily ESPN box-score snapshots. Only observed data; no invented player impacts."""
import math, json, os
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pandas as pd
import requests
from update_data import atomic, norm
ROOT=Path(__file__).resolve().parent
LEAGUES={'nba':'basketball/nba','ncaab':'basketball/mens-college-basketball','nfl':'football/nfl','ncaaf':'football/college-football','nhl':'hockey/nhl'}
FIELDS='offensive_efficiency defensive_efficiency team_rating strength_of_schedule pace epa_offense epa_defense expected_goals_for expected_goals_against player_impact injury_impact lineup_impact roster_change'.split()
def get(league, endpoint, **params):
    r=requests.get(f'https://site.api.espn.com/apis/site/v2/sports/{league}/{endpoint}',params=params,timeout=30); r.raise_for_status(); return r.json()
def number(x):
    try:
        v=float(str(x).replace(',','')); return v if math.isfinite(v) else None
    except (ValueError,TypeError): return None
def metrics(sport, stats, points):
    def val(*keys):
        return next((v for k in keys if (v:=number(stats.get(k))) is not None),None)
    if sport in ('nba','ncaab'):
        def attempts(k):
            try:return float(str(stats[k]).split('-')[1])
            except (KeyError,IndexError,ValueError):return None
        fga=attempts('fieldGoalsMade-fieldGoalsAttempted'); fta=attempts('freeThrowsMade-freeThrowsAttempted'); orb=val('offensiveRebounds'); tov=val('totalTurnovers','turnovers')
        if None not in (fga,fta,orb,tov):
            p=fga+.44*fta-orb+tov
            if p>0:return 100*points/p,p
    elif sport in ('nfl','ncaaf'):
        plays=val('totalOffensivePlays','totalPlays'); yards=val('totalYards')
        if plays and plays>0 and yards is not None:return yards/plays,plays
    else:
        shots=val('shotsOnGoal','shots')
        if shots and shots>0:return points/shots,shots
    return None,None

def collect(sport, root=ROOT, now=None):
    now=now or datetime.now(timezone.utc); league=LEAGUES[sport]
    history=pd.read_csv(root/f'{sport}_betting_data.csv'); teams={norm(t):t for t in set(history.home_team.dropna())|set(history.away_team.dropna())}
    alias=root/'team_aliases.json'
    if alias.exists():teams.update({norm(k):v for k,v in json.loads(alias.read_text()).get(sport,{}).items() if v in teams.values()})
    state=root/'automation_data'/f'{sport}_advanced_games.json'; games=json.loads(state.read_text()) if state.exists() else {}
    for offset in range(1,4):
        day=(now-timedelta(days=offset)).strftime('%Y%m%d')
        board=get(league,'scoreboard',dates=day,limit=1000,**({'groups':80} if sport=='ncaab' else {'groups':80} if sport=='ncaaf' else {}))
        for event in board.get('events',[]):
            eid=event['id']; comp=event['competitions'][0]
            if eid in games or not comp['status']['type'].get('completed'):continue
            competitors=comp['competitors']; mapped=[teams.get(norm(c['team']['displayName'])) for c in competitors]
            if len(mapped)!=2 or None in mapped:continue
            summary=get(league,'summary',event=eid); boxes={str(b['team']['id']):{s['name']:s.get('displayValue') for s in b.get('statistics',[])} for b in summary.get('boxscore',{}).get('teams',[])}
            scores=[number(c.get('score')) for c in competitors]
            if None in scores:continue
            m=[metrics(sport,boxes.get(str(c['team']['id']),{}),p) for c,p in zip(competitors,scores)]
            games[eid]={'observed':now.isoformat(),'date':event['date'],'rows':[dict(Team=mapped[i],offensive_efficiency=m[i][0],defensive_efficiency=m[1-i][0],pace=m[i][1],team_rating=scores[i]-scores[1-i]) for i in range(2)]}
    atomic(state,json.dumps(games,allow_nan=False).encode())
    rows=[]
    for g in sorted(games.values(),key=lambda g:g['date']):
        if pd.Timestamp(g['observed'])<=pd.Timestamp(now):rows.extend(g['rows'])
    if not rows:raise RuntimeError('No matched completed games; check team aliases and provider coverage')
    frame=pd.DataFrame(rows); snapshots=[]
    for team,g in frame.groupby('Team'):
        record={'Team':team,'available_at':now.isoformat(),**dict.fromkeys(FIELDS)}
        for k in ('offensive_efficiency','defensive_efficiency','pace','team_rating'):
            values=pd.to_numeric(g[k].tail(10),errors='coerce').dropna(); record[k]=values.mean() if len(values) else None
        snapshots.append(record)
    path=root/f'{sport}_provider_stats_history.csv'; new=pd.DataFrame(snapshots)
    if path.exists():new=pd.concat([pd.read_csv(path),new],ignore_index=True)
    new=new.drop_duplicates(['Team','available_at'],keep='last'); atomic(path,new.to_csv(index=False).encode()); print(sport,len(snapshots),'teams; coverage',new[FIELDS].notna().sum().to_dict())
if __name__=='__main__':
    failed=[]
    for sport in LEAGUES:
        try:collect(sport)
        except Exception as e:print(sport,type(e).__name__,str(e));failed.append(sport)
    if failed:raise SystemExit(1)
