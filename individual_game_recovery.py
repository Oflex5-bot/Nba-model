"""Targeted college recovery. Run from project root with existing backfill module.
Only writes complete, uniquely matched games; checkpoints each attempt.
"""
import argparse, csv, hashlib, json, shutil, zipfile
from pathlib import Path
import pandas as pd
import backfill_advanced as b

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'automation_data' / 'individual_recovery'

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
    # Exact date only; discrepancies require independently verified corrections.
    year = day.year + int(sport=='ncaab' and day.month>=7) - int(sport=='ncaaf' and day.month<=2)
    events = b.college_events_by_date(sport, year).get(stem, [])
    candidates = []
    for event in events:
        parsed = b.parse_event(event)
        if not parsed: continue
        match = b.match_game(*parsed, {sig}, teams, {} if sport=='ncaaf' else ids, sport=sport)
        if match and pd.Timestamp(event['date']).strftime('%Y%m%d')==stem:
            candidates.append((event, match))
    if len(candidates)!=1: return f'provider_matches_{len(candidates)}', None
    event, (cs,names,scores,_) = candidates[0]
    eid = str(event['id'])
    if eid in owners and (owners[eid]!=stem or not old or str(old[0]['id'])!=eid):
        return 'event_id_conflict', None
    new = b.collect_game(sport,event,cs,names,scores)
    if old:
        # Preserve original event identity and metadata, fill missing values only.
        original = old[0]
        new = b.merge_game(original,new)
        new = {**original, **new, 'id':original['id'], 'date':original['date'], 'team_ids':original.get('team_ids',new['team_ids']), 'recovery_source_event':eid}
    if not b.statistics_complete(new): return 'provider_statistics_missing', None
    return 'recovered', new

def main():
    p=argparse.ArgumentParser(); p.add_argument('--retry-unresolved',action='store_true'); p.add_argument('--limit',type=int,default=250); a=p.parse_args()
    if a.limit<1: p.error('limit must be positive')
    WORK.mkdir(parents=True,exist_ok=True)
    source=ROOT/'individual_unresolved_games.csv'
    with source.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    statefile=WORK/'checkpoint.json'; state=b.read_json(statefile,{})
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if state.get('input_sha256')!=digest: state={'input_sha256':digest,'results':{}}
    results=state['results']; attempted=0
    try:
        for sport in ('ncaaf','ncaab'):
            history=pd.read_csv(ROOT/f'{sport}_betting_data.csv',usecols=['date','home_team','away_team','home_score','away_score'])
            history['date']=pd.to_datetime(history.date,utc=True,errors='coerce').dt.normalize()
            for k in ('home_score','away_score'): history[k]=pd.to_numeric(history[k],errors='coerce')
            history=history.dropna().drop_duplicates(); teams,ids=b.load_team_mapping(sport,history)
            expected={d:set(zip(g.home_team,g.away_team,g.home_score,g.away_score)) for d,g in history.groupby('date')}
            folder=ROOT/'automation_data'/'historical_boxscores'/sport; folder.mkdir(parents=True,exist_ok=True)
            owners={str(g['id']):p.stem for p in folder.glob('*.json') for g in b.read_json(p,[])}
            for i,row in enumerate(rows):
                if row['sport']!=sport or attempted>=a.limit: continue
                key=str(i); prior=results.get(key,{})
                if prior and (not a.retry_unresolved or prior['status'] in ('recovered','already_complete')): continue
                attempted+=1; day=pd.Timestamp(row['date'],tz='UTC'); path=folder/f'{day:%Y%m%d}.json'
                games=b.read_json(path,[]); exp=expected.get(day,set())
                try:
                    status,new=recover(row,exp,teams,ids,games,owners)
                    if new is not None:
                        backup=WORK/'backups'/sport/path.name; backup.parent.mkdir(parents=True,exist_ok=True)
                        if path.exists() and not backup.exists(): shutil.copy2(path,backup)
                        games=[g for g in games if str(g['id'])!=str(new['id'])]+[new]
                        b.write_json(path,games); owners[str(new['id'])]=path.stem
                except Exception as exc: status='error: '+str(exc)
                results[key]={**row,'status':status}; b.write_json(statefile,state)
                print(f"{i+1}/{len(rows)} {sport} {row['date']} {row['team_1']} vs {row['team_2']}: {status}",flush=True)
    finally:
        with zipfile.ZipFile(ROOT/'individual_recovery_report.zip','w',zipfile.ZIP_DEFLATED) as z:
            z.writestr('results.json',json.dumps({'total_targets':len(rows),'attempted_this_run':attempted,'results':results},indent=2))
            z.write(source,source.name)
        print('Report: individual_recovery_report.zip',flush=True)

if __name__=='__main__': main()
