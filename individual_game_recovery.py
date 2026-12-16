"""Targeted college recovery. Run from project root with existing backfill module.
Only writes complete, uniquely matched games; checkpoints each attempt.
"""
import argparse, csv, hashlib, json, shutil, zipfile, time
import requests
from pathlib import Path
import pandas as pd
import backfill_advanced as b

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'automation_data' / 'individual_recovery_v5'
HISTORY_DATES = {}

def signature(row, expected):
    names = (row['team_1'], row['team_2'])
    scores = [row.get('score_1'), row.get('score_2')]
    matches = []
    for s in expected:
        for t in (s, (s[1], s[0], s[3], s[2])):
            if t[:2] == names and all(not x or float(x)==y for x,y in zip(scores,t[2:])):
                matches.append(s); break
    return matches[0] if len(matches)==1 else None

def recover(row, expected, teams, ids, games, owners):
    sport, day = row['sport'], pd.Timestamp(row['date'], tz='UTC')
    stem = day.strftime('%Y%m%d')
    sig = signature(row, expected)
    if sig is None: return 'ambiguous_history', None
    old = [g for g in games if b.existing_signature(g, expected)==sig]
    if len(old)>1: return 'duplicate_cache_review', None
    if old and b.statistics_complete(old[0]): return 'already_complete', None
    # Use the known event ID first; then check provider schedules on adjacent dates.
    year = day.year + int(sport=='ncaab' and day.month>=7) - int(sport=='ncaaf' and day.month<=2)
    ambiguous_groups = []
    events = []
    errors = []
    eid = row.get('event_id','').strip()
    if eid.isdigit():
        try:
            summary = b.get(b.LEAGUES[sport], 'summary', event=eid)
            header = summary.get('header', {})
            if str(header.get('id')) == eid and header.get('competitions'):
                event = dict(header)
                event['date'] = header['competitions'][0].get('date') or header.get('date')
                events.append(event)
        except Exception as exc:
            errors.append(str(exc))
    def candidates(events):
        found = {}
        for event in events:
            parsed = b.parse_event(event)
            if not parsed: continue
            stamp = pd.to_datetime(event.get('date'), utc=True, errors='coerce')
            if pd.isna(stamp) or abs((stamp.normalize()-day).days)>1: continue
            match = b.match_game(*parsed, {sig}, teams, {} if event.get('recovery_provider')=='cfbd' else ids, sport=sport)
            if not match: continue
            # Do not move a game that also belongs to an adjacent historical date.
            if stamp.normalize()!=day:
                adjacent = HISTORY_DATES.get(stamp.normalize(),set())
                if sig in adjacent or (sig[1],sig[0],sig[3],sig[2]) in adjacent: continue
            found[(event.get('recovery_provider','espn'),str(event['id']))]=(event,match)
        return list(found.values())
    def attempt(found):
        if len(found)>1:
            ambiguous_groups.append([(e.get("recovery_provider","espn"),str(e["id"])) for e,_ in found])
        if len(found)!=1: return None
        event,(cs,names,scores,_) = found[0]
        event_id=str(event['id'])
        if event_id in owners and (owners[event_id]!=stem or not old or str(old[0]['id'])!=event_id): return None
        new=b.collect_game(sport,event,cs,names,scores)
        if old:
            original=old[0]
            # Keep original row order aligned with original scores and IDs.
            by_team={r['Team']:r for r in new['rows']}
            if set(by_team)!=set(r['Team'] for r in original['rows']): return None
            new['rows']=[by_team[r['Team']] for r in original['rows']]
            new=b.merge_game(original,new)
            new={**original,**new,'id':original['id'],'date':original['date'],'scores':original.get('scores', [scores[names.index(r['Team'])] for r in original['rows']]),'team_ids':original.get('team_ids',[new['team_ids'][names.index(r['Team'])] for r in original['rows']]),'recovery_source_event':event_id}
        if b.statistics_complete(new): return new
        return None
    # A previously verified cache supplies the exact team IDs and scores.
    # Do not depend on the summary header containing a complete scoreboard.
    if old and old[0].get('verified_match') and eid == str(old[0].get('id')):
        original=old[0]
        names=[r['Team'] for r in original.get('rows', [])]
        tids=original.get('team_ids', [])
        scores=original.get('scores', [])
        if len(names)==len(tids)==len(scores)==2 and (tuple(names+list(scores))==sig or tuple(names[::-1]+list(scores[::-1]))==sig):
            cs=[{'team':{'id':str(tid),'location':name,'displayName':name}} for tid,name in zip(tids,names)]
            try:
                new=b.collect_game(sport,{'id':eid,'date':original['date']},cs,names,scores)
                new=b.merge_game(original,new)
                if b.statistics_complete(new): return 'recovered',new
            except Exception as exc: errors.append(str(exc))
    direct=candidates(events)
    try:
        new=attempt(direct)
        if new is not None: return 'recovered',new
    except Exception as exc: errors.append(str(exc))
    alternative=[]
    for season in sorted({year, day.year}):
        try:
            index=b.college_events_by_date(sport,season)
            for delta in (0,-1,1):
                alternative.extend(index.get((day+pd.Timedelta(days=delta)).strftime('%Y%m%d'),[]))
        except Exception as exc: errors.append(str(exc))
    found=candidates(alternative)
    # Try each independent provider separately; never choose between
    # ambiguous games within a provider. Prefer exact dates.
    for provider in sorted({x[0].get('recovery_provider','espn') for x in found}):
        group=[x for x in found if x[0].get('recovery_provider','espn')==provider]
        exact=[x for x in group if pd.to_datetime(x[0]['date'],utc=True).normalize()==day]
        try:
            new=attempt(exact or group)
            if new is not None: return 'recovered',new
        except Exception as exc: errors.append(str(exc))
    # One bounded scoreboard lookup per date, without expanded conferences.
    if True:  # A matched event can still lack statistics; try the scoreboard source.
        try:
            board=b.get_scoreboard(sport,stem)
            board=board.get('events',[]) if isinstance(board,dict) else board
            board_matches=candidates(board)
            new=attempt(board_matches)
            found=found+board_matches
            if new is not None: return 'recovered',new
        except Exception as exc: errors.append(str(exc))
    if errors: return 'provider_error: '+ '; '.join(errors)[:500],None
    if ambiguous_groups: return 'ambiguous_provider_review',None
    return ('provider_statistics_missing' if direct or found else 'provider_matches_0'),None

def main():
    p=argparse.ArgumentParser(); p.add_argument('--retry-unresolved',action='store_true'); p.add_argument('--limit',type=int,default=250); p.add_argument('--audit-only',action='store_true'); a=p.parse_args()
    if a.limit<1: p.error('limit must be positive')
    global HISTORY_DATES, WORK
    b.REFRESH_INCOMPLETE = False
    if a.audit_only: WORK = ROOT / 'automation_data' / 'individual_audit_v5'
    WORK.mkdir(parents=True,exist_ok=True)
    source=ROOT/'individual_unresolved_games.csv'
    with source.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    statefile=WORK/'checkpoint.json'; state=b.read_json(statefile,{})
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if state.get('input_sha256')!=digest: state={'input_sha256':digest,'results':{}}
    results=state['results']; attempted=0
    previous=b.read_json(ROOT/'automation_data'/'individual_recovery_v4'/'checkpoint.json',{})
    if previous.get('input_sha256')==digest:
        for key,value in previous.get('results',{}).items():
            if value.get('status') in ('recovered','already_complete'): results.setdefault(key,value)
    try:
        for sport in ('ncaaf','ncaab'):
            history=pd.read_csv(ROOT/f'{sport}_betting_data.csv',usecols=['date','home_team','away_team','home_score','away_score'])
            history['date']=pd.to_datetime(history.date,utc=True,errors='coerce').dt.normalize()
            for k in ('home_score','away_score'): history[k]=pd.to_numeric(history[k],errors='coerce')
            history=history.dropna().drop_duplicates(); teams,ids=b.load_team_mapping(sport,history)
            expected={d:set(zip(g.home_team,g.away_team,g.home_score,g.away_score)) for d,g in history.groupby('date')}
            HISTORY_DATES=expected
            folder=ROOT/'automation_data'/'historical_boxscores'/sport; folder.mkdir(parents=True,exist_ok=True)
            owners={str(g['id']):p.stem for p in folder.glob('*.json') for g in b.read_json(p,[])}
            for i,row in enumerate(rows):
                if row['sport']!=sport or attempted>=a.limit: continue
                key=str(i); prior=results.get(key,{})
                if prior and (not a.retry_unresolved or prior['status'] in ('recovered','already_complete')): continue
                attempted+=1; day=pd.Timestamp(row['date'],tz='UTC'); path=folder/f'{day:%Y%m%d}.json'
                games=b.read_json(path,[]); exp=expected.get(day,set())
                if a.audit_only:
                    sig=signature(row,exp)
                    matched=[g for g in games if sig is not None and b.existing_signature(g,exp)==sig]
                    status=('ambiguous_history' if sig is None else 'duplicate_cache_review' if len(matched)>1 else 'already_complete' if matched and b.statistics_complete(matched[0]) else 'matched_missing_statistics' if matched else 'unmatched_history')
                    results[key]={**row,'status':status}; b.write_json(statefile,state)
                    print(f'{i+1}/{len(rows)} {sport} {row["date"]}: {status}',flush=True)
                    continue
                try:
                    for retry in range(3):
                        status,new=recover(row,exp,teams,ids,games,owners)
                        if not (status.startswith('provider_error') and any(t in status.lower() for t in ('timeout','timed out','connection','503','502','504'))): break
                        if retry<2: time.sleep(2**(retry+1))
                    if new is not None:
                        backup=WORK/'backups'/sport/path.name; backup.parent.mkdir(parents=True,exist_ok=True)
                        if path.exists() and not backup.exists(): shutil.copy2(path,backup)
                        games=[g for g in games if str(g['id'])!=str(new['id'])]+[new]
                        b.write_json(path,games); owners[str(new['id'])]=path.stem
                except Exception as exc: status='error: '+str(exc)
                results[key]={**row,'status':status}; b.write_json(statefile,state)
                print(f"{i+1}/{len(rows)} {sport} {row['date']} {row['team_1']} vs {row['team_2']}: {status}",flush=True)
    finally:
        with zipfile.ZipFile(ROOT/('individual_audit_report.zip' if a.audit_only else 'individual_recovery_report.zip'),'w',zipfile.ZIP_DEFLATED) as z:
            z.writestr('results.json',json.dumps({'total_targets':len(rows),'attempted_this_run':attempted,'results':results},indent=2))
            z.write(source,source.name)
        print('Report: individual_recovery_report.zip',flush=True)

if __name__=='__main__': main()


