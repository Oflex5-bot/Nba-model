"""Targeted college identity repair. Conflicting observations are quarantined, not guessed."""
import argparse, re, json, shutil, zipfile, ast
from pathlib import Path
import pandas as pd
ALIASES={'ncaaf':{'gardner webb','n dakota state'},'ncaab':{'e washington','loyola md','md e shore','n dakota state','st francis ny','st francis pa','st thomas minn','tx arlington','ut rio grande'}}
def key(s):
    return re.sub(r'[^a-z0-9]+',' ',re.sub(r'\s+NCAA\s*$','',str(s).replace('*',''),flags=re.I).lower()).strip()
def canonical(sport,s):
    k=key(s)
    return k if k in ALIASES.get(sport,set()) else s

def game_rows(sport, rows):
    out={}
    for row in rows:
        r=dict(row); r['Team']=canonical(sport,r['Team'])
        t=r['Team']
        if t in out and out[t]!=r:
            raise ValueError(f'Ambiguous same-game identity: {sport} {t}')
        out[t]=r
    return list(out.values())

def reconcile(sport, frame):
    d=frame.copy(); d['Team']=d.Team.map(lambda x:canonical(sport,x)); d['_key']=d.Team.map(key)
    d['_stamp']=pd.to_datetime(d.available_at,format='mixed',utc=True,errors='raise')
    keys=['_key','_stamp']; dup=d.duplicated(keys,False); bad=d.loc[dup].copy(); cols=list(frame.columns); fields=[c for c in cols if c not in ('Team','available_at')]; rows=[]; conflicts=0
    for (k,stamp),g in bad.groupby(keys):
        if g.Team.nunique()>1: raise ValueError(f'Unverified alias collision: {sport} {k}')
        r=g.iloc[0][cols].to_dict(); r['available_at']=stamp.isoformat()
        for c in fields:
            v=g[c].dropna().unique()
            if len(v)>1: r[c]=None; conflicts+=1
            elif len(v)==1: r[c]=v[0]
        rows.append(r)
    out=pd.concat([d.loc[~dup,cols],pd.DataFrame(rows,columns=cols)],ignore_index=True)
    return out,bad[cols],conflicts

def safe_history(sport,frame,path):
    out,bad,n=reconcile(sport,frame)
    if n:
        q=path.parent/'automation_data'/'identity_quarantine'; q.mkdir(parents=True,exist_ok=True)
        import uuid
        bad.to_csv(q/f'{sport}_{uuid.uuid4().hex}.csv',index=False)
    return out

def patch(root,apply):
    report={}; changes={}
    p=root/'update_advanced.py'; s=p.read_text()
    marker='from phase7_permanent_fix import canonical, game_rows, safe_history'
    if marker not in s:
        def replace(a,b):
            nonlocal s
            if s.count(a)!=1: raise ValueError('Unexpected collector source: '+a[:80])
            s=s.replace(a,b)
        replace('from update_data import atomic, norm','from update_data import atomic, norm\n'+marker)
        replace('    grouped = defaultdict(set)\n\n    for team in valid:', '    valid = {canonical(sport, t) for t in valid}\n    grouped = defaultdict(set)\n\n    for team in valid:')
        replace('str(key): value\n\n        for key, value in ids.items()\n\n        if value in valid','str(key): canonical(sport, value)\n\n        for key, value in ids.items()\n\n        if canonical(sport, value) in valid')
        replace('r\n\n                for r in game.get("rows", [])\n\n                if r.get("Team") in valid','r\n\n                for r in game_rows(sport, game.get("rows", []))\n\n                if r.get("Team") in valid')
        replace('new = new.drop_duplicates(\n\n        ["Team", "available_at"],\n\n        keep="last",\n\n    )','new = safe_history(sport, new, path)')
        replace('data[\n\n            ["Team", "available_at"] + FIELDS\n\n        ].drop_duplicates(\n\n            ["Team", "available_at"],\n\n            keep="last",\n\n        ).to_csv(index=False).encode()','safe_history(sport, data[["Team", "available_at"] + FIELDS], path).to_csv(index=False).encode()')
    changes[p]=s
    p=root/'backfill_advanced.py'; s=p.read_text(); marker='from phase7_permanent_fix import game_rows'
    if marker not in s:
        s=s.replace('from update_advanced import (',marker+'\nfrom update_advanced import (',1)
        a='for row in game.get("rows", []):'; start=s.index('def snapshots('); end=s.index('    output = []',start); part=s[start:end]; assert part.count(a)==1; s=s[:start]+part.replace(a,'for row in game_rows(sport, game.get("rows", [])):')+s[end:]
    changes[p]=s
    for p,s in changes.items(): ast.parse(s)
    plans=[]
    for sport in ALIASES:
        p=root/f'{sport}_provider_stats_history.csv'; d=pd.read_csv(p); out,bad,n=reconcile(sport,d); plans.append((p,out,bad)); report[sport]={'rows_before':len(d),'rows_after':len(out),'conflicting_values_quarantined':n,'duplicate_rows_after':int(out.assign(k=out.Team.map(key),t=pd.to_datetime(out.available_at,format='mixed',utc=True)).duplicated(['k','t'],False).sum())}
    if apply:
        for p,s in changes.items():
            backup=p.with_suffix('.py.pre_permanent');
            if not backup.exists(): shutil.copy2(p,backup)
            tmp=p.with_suffix('.tmp'); tmp.write_text(s); tmp.replace(p)
        for p,out,bad in plans:
            backup=p.with_suffix('.csv.pre_permanent');
            if not backup.exists(): shutil.copy2(p,backup)
            if not bad.empty: bad.to_csv(root/f'{p.stem}_quarantine.csv',index=False)
            tmp=p.with_suffix('.tmp'); out.to_csv(tmp,index=False); tmp.replace(p)
    with zipfile.ZipFile(root/'phase7_permanent_report.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('summary.json',json.dumps({'applied':apply,'sports':report},indent=2))
        for p,out,bad in plans: z.writestr(p.stem+'_quarantine.csv',bad.to_csv(index=False))
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent); p.add_argument('--apply',action='store_true'); a=p.parse_args(); patch(a.root,a.apply)
