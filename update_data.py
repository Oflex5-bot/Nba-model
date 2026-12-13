"""Capture pregame quotes and merge completed games; never invent missing odds."""
import os, json, re, math, tempfile
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import pandas as pd
import requests
ROOT=Path(__file__).resolve().parent
SPORTS=dict(nfl='americanfootball_nfl',nhl='icehockey_nhl',ncaaf='americanfootball_ncaaf',ncaab='basketball_ncaab',nba='basketball_nba')
COLS='date home_team away_team home_score away_score home_point_spread over_under home_money_line away_money_line home_point_spread_line away_point_spread_line over_line under_line'.split()
def norm(s): return re.sub(r'[^a-z0-9]+',' ',str(s).lower()).strip()
def atomic(path, content):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f: f.write(content); tmp=f.name
    os.replace(tmp,path)
def api(sport, endpoint, **params):
    r=requests.get(f'https://api.the-odds-api.com/v4/sports/{sport}/{endpoint}/',params=dict(apiKey=os.environ['ODDS_API_KEY'],**params),timeout=30)
    if r.status_code!=200: raise RuntimeError(f'{sport}/{endpoint}: HTTP {r.status_code}')
    result=r.json()
    if not isinstance(result,list): raise ValueError('Unexpected response')
    return result
def stamp(s): return pd.Timestamp(s).tz_convert('UTC')
def quote(g, now, book):
    start=stamp(g['commence_time'])
    if now>=start:return None
    out={}
    for b in g.get('bookmakers',[]):
        if b['key']!=book:continue
        for m in b.get('markets',[]):
            try:
                t=stamp(m.get('last_update') or b['last_update'])
                if not t<=now<start:continue
                names=['Over','Under'] if m['key']=='totals' else [g['home_team'],g['away_team']]
                a,c=[next(x for x in m['outcomes'] if x['name']==n) for n in names]
                prices=[float(x['price']) for x in (a,c)]
                if not all(math.isfinite(x) and abs(x)>=100 for x in prices):continue
                if m['key']=='h2h': vals=dict(zip(['home_money_line','away_money_line'],prices))
                elif m['key']=='spreads' and float(a['point'])==-float(c['point']): vals=dict(home_point_spread=float(a['point']),away_point_spread=float(c['point']),home_point_spread_line=prices[0],away_point_spread_line=prices[1])
                elif m['key']=='totals' and float(a['point'])==float(c['point'])>0: vals=dict(over_under=float(a['point']),over_line=prices[0],under_line=prices[1])
                else:continue
                if not all(math.isfinite(v) for v in vals.values()):continue
                out[m['key']]={'time':t.isoformat(),'values':vals}
            except (KeyError,ValueError,TypeError,StopIteration):continue
    return out

def update(sport, odds, scores, now, root=ROOT, book='draftkings'):
    path=root/f'{sport}_betting_data.csv'; d=pd.read_csv(path,low_memory=False)
    if not set(COLS)<=set(d.columns):raise ValueError('Missing required CSV columns')
    state=root/'automation_data'/f'{sport}_quotes.json'; pending=json.loads(state.read_text()) if state.exists() else {}
    aliases=root/'team_aliases.json'; mapping=json.loads(aliases.read_text()).get(sport,{}) if aliases.exists() else {}
    teams={norm(t):t for t in set(d.home_team.dropna())|set(d.away_team.dropna())}; teams.update({norm(k):v for k,v in mapping.items() if v in teams.values()})
    for g in odds:
        q=quote(g,now,book)
        if not q:continue
        item=pending.setdefault(g['id'],{'markets':{},'start':g['commence_time']})
        if item['start']!=g['commence_time']:item.update(start=g['commence_time'],markets={})
        for k,v in q.items():
            if k not in item['markets'] or v['time']>=item['markets'][k]['time']:item['markets'][k]=v
    keys=set(zip(pd.to_datetime(d.date).dt.strftime('%Y-%m-%d'),d.home_team,d.away_team)); rows=[]; unmatched=set()
    for g in scores:
        if g.get('completed') is not True or not g.get('scores'):continue
        start=stamp(g['commence_time']); date=start.tz_convert('America/New_York').strftime('%Y-%m-%d')
        if start>=now:continue
        h,a=[teams.get(norm(g[k])) for k in ('home_team','away_team')]
        if not h or not a:unmatched.update(g[k] for k in ('home_team','away_team') if norm(g[k]) not in teams);continue
        if (date,h,a) in keys:pending.pop(g['id'],None);continue
        try:
            hs,aws=[float(next(x['score'] for x in g['scores'] if x['name']==g[k])) for k in ('home_team','away_team')]
            if not all(math.isfinite(x) and x>=0 and x.is_integer() for x in (hs,aws)):continue
        except (ValueError,TypeError,StopIteration,KeyError):continue
        row=dict(date=date,home_team=h,away_team=a,home_score=hs,away_score=aws,total_points=hs+aws,point_margin_game=hs-aws,automation_event_id=g['id'])
        item=pending.get(g['id'],{})
        if item.get('start')==g['commence_time']:
            for k,v in item['markets'].items():
                if stamp(v['time'])<start:row.update(v['values']);row['automation_'+k+'_quote_at']=v['time'];row['automation_book']=book
        rows.append(row);keys.add((date,h,a));pending.pop(g['id'],None)
    if rows:
        result=pd.concat([d,pd.DataFrame(rows)],ignore_index=True);atomic(path,result.to_csv(index=False).encode())
    atomic(state,json.dumps(pending,sort_keys=True).encode());return {'added':len(rows),'unmatched':sorted(unmatched),'pending':len(pending)}
if __name__=='__main__':
    failures=[]
    for sport,key in SPORTS.items():
        try:
            odds=api(key,'odds',regions='us',markets='h2h,spreads,totals',oddsFormat='american');scores=api(key,'scores',daysFrom=3)
            print(sport,update(sport,odds,scores,pd.Timestamp.now(tz='UTC'),book=os.getenv('HISTORY_BOOK','draftkings')),flush=True)
        except Exception as e:print(sport,type(e).__name__,flush=True);failures.append(sport)
    if failures:raise SystemExit('Failed: '+','.join(failures))
