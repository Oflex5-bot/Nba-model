"""Resumable historical ESPN boxscore reconstruction; never rewrites live snapshots."""
import argparse, json, time, random
import requests
from pathlib import Path
from collections import defaultdict
import pandas as pd
from update_advanced import LEAGUES, FIELDS, WINDOWS, clean, match, metrics, number, get as provider_get
from update_data import atomic
ROOT=Path(__file__).resolve().parent

def get(league, endpoint, **params):
    for attempt in range(6):
        try:
            return provider_get(league, endpoint, **params)
        except (requests.RequestException, ValueError) as exc:
            response=getattr(exc,'response',None)
            status=response.status_code if response is not None else None
            if status is not None and status not in (408,429,500,502,503,504): raise
            if attempt==5: raise
            delay=min(60,2**(attempt+1))+random.random()
            if response is not None:
                try: delay=max(delay,float(response.headers.get('Retry-After',0)))
                except ValueError: pass
            print(f'API retry {attempt+1}/5 in {delay:.1f}s: {exc}',flush=True)
            time.sleep(delay)


def snapshots(games, dates, sport):
    by=defaultdict(list)
    for g in games:
        for row in g['rows']: by[row['Team']].append((pd.Timestamp(g['date']),row))
    out=[]
    for team, entries in by.items():
        entries.sort(key=lambda x:x[0]); j=0; recent=[]
        for day in dates:
            # Two full calendar days of separation from event start; reconstructed, not archived timestamps.
            stamp=day-pd.Timedelta(days=1)
            while j<len(entries) and entries[j][0].normalize() < stamp-pd.Timedelta(days=1):
                recent.append(entries[j]); j+=1
            recent=[x for x in recent if x[0]>=stamp-pd.Timedelta(days=WINDOWS[sport]+1)]
            if not recent: continue
            r=dict(Team=team,available_at=stamp.isoformat(),**dict.fromkeys(FIELDS))
            for k in ('offensive_efficiency','defensive_efficiency','pace','team_rating'):
                v=[x[1][k] for x in recent[-10:] if x[1][k] is not None]
                if v:r[k]=sum(v)/len(v)
            out.append(r)
    return pd.DataFrame(out,columns=['Team','available_at']+FIELDS)

def run(sport,limit):
    h=pd.read_csv(ROOT/f'{sport}_betting_data.csv',usecols=['date','home_team','away_team','home_score','away_score'])
    h['date']=pd.to_datetime(h.date,utc=True,errors='coerce').dt.normalize(); h=h.dropna()
    h=h[h.date<pd.Timestamp.now(tz='UTC').normalize()]
    teams={clean(t):t for t in set(h.home_team)|set(h.away_team)}
    dates=sorted(h.date.unique()); cache=ROOT/'automation_data'/'historical_boxscores'/sport; cache.mkdir(parents=True,exist_ok=True)
    pending=[d for d in dates if not (cache/f'{d:%Y%m%d}.json').exists()]
    for day in pending[:limit]:
        failure=cache/f'{day:%Y%m%d}.failed'
        try:
            target=h[h.date==day]; expected={(r.home_team,r.away_team,float(r.home_score),float(r.away_score)) for r in target.itertuples()}
            board=get(LEAGUES[sport],'scoreboard',dates=day.strftime('%Y%m%d'),limit=1000,**({'groups':50} if sport=='ncaab' else {'groups':80} if sport=='ncaaf' else {}))
            rows=[]; malformed=0
            if not isinstance(board,dict) or not isinstance(board.get('events'),list):
                raise ValueError('Invalid scoreboard: missing events list')
            for e in board['events']:
                competitions=e.get('competitions') if isinstance(e,dict) else None
                if not isinstance(competitions,list) or not competitions or not isinstance(competitions[0],dict):
                    malformed+=1; continue
                c=competitions[0]; cs=c.get('competitors')
                if not isinstance(cs,list) or len(cs)!=2 or any(not isinstance(x,dict) or not isinstance(x.get('team'),dict) or not x['team'].get('id') for x in cs):
                    malformed+=1; continue
                status=c.get('status') or e.get('status') or {}
                if not (status.get('type') or {}).get('completed'):continue
                if not e.get('id') or not e.get('date'):
                    malformed+=1; continue
                cs=sorted(cs,key=lambda x:x.get('homeAway')!='home'); names=[match(x['team'],teams) for x in cs]; scores=[number(x.get('score')) for x in cs]
                if (*names,*scores) not in expected:continue
                summary=get(LEAGUES[sport],'summary',event=e['id']); boxes={str(b['team']['id']):{k:s.get('displayValue',s.get('value')) for s in b.get('statistics',[]) for k in (s.get('name'),s.get('abbreviation'),s.get('label')) if k} for b in summary.get('boxscore',{}).get('teams',[])}
                m=[metrics(sport,boxes.get(str(x['team']['id']),{}),p) for x,p in zip(cs,scores)]
                if any(x[0] is None for x in m):continue
                rows.append({'id':e['id'],'date':e['date'],'rows':[dict(Team=names[i],offensive_efficiency=m[i][0],defensive_efficiency=m[1-i][0],pace=m[i][1],team_rating=scores[i]-scores[1-i]) for i in range(2)]})
            matched={(g['rows'][0]['Team'],g['rows'][1]['Team']) for g in rows}
            expected_pairs={(r[0],r[1]) for r in expected}
            missing=expected_pairs-matched
            if malformed or missing:
                audit={'malformed_events':malformed,'expected_pairs':len(expected_pairs),'matched_pairs':len(matched),'unmatched_pairs':sorted(missing)}
                atomic(cache/f'{day:%Y%m%d}.coverage',json.dumps(audit).encode())
                print(sport,day.date(),'coverage warning:',len(missing),'unmatched pairs;',malformed,'malformed events',flush=True)
            else:
                (cache/f'{day:%Y%m%d}.coverage').unlink(missing_ok=True)
            if not rows and expected:
                raise ValueError('No matched boxscores; date retained for retry')
            atomic(cache/f'{day:%Y%m%d}.json',json.dumps(rows,allow_nan=False).encode()); print(sport,day.date(),len(rows),'matched boxscores',flush=True)
            failure.unlink(missing_ok=True)
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
            atomic(failure,str(exc).encode())
            print(sport,day.date(),'FAILED; will retry next run:',exc,flush=True)
        time.sleep(0.25)
    games={g['id']:g for p in sorted(cache.glob('*.json')) for g in json.loads(p.read_text())}
    frame=snapshots(list(games.values()),dates,sport)
    atomic(ROOT/f'{sport}_provider_stats_reconstructed.csv',frame.to_csv(index=False).encode())
    print(sport,'cached games',len(games),'snapshots',len(frame),'remaining dates',sum(not (cache/f'{d:%Y%m%d}.json').exists() for d in dates),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('sports',nargs='*',default=['nfl','nhl','ncaaf','ncaab','nba']); p.add_argument('--days',type=int,default=10); a=p.parse_args()
    if a.days<1: p.error('--days must be positive')
    for sport in a.sports:run(sport,a.days)
