"""Integrate audited history without moving advanced-stat files. Default: check only."""
import argparse, hashlib, json, ast, os, shutil
from pathlib import Path
SPORTS=('nfl','nhl','ncaaf','ncaab','nba')
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main(root, apply):
    clean=root/'phase4_clean_history'
    report=json.loads((clean/'integrity_report.json').read_text())
    changes={}
    for s in SPORTS:
        original=root/f'{s}_betting_data.csv'; audited=clean/original.name
        if digest(original)!=report[s]['original_sha256']:
            raise RuntimeError(f'{s}: original changed; rerun phase4_integrity_fix.py first')
        import pandas as pd
        a=pd.read_csv(audited,low_memory=False); b=pd.read_csv(original,low_memory=False)
        if list(a.columns)!=list(b.columns) or len(a)!=report[s]['training_rows']:
            raise RuntimeError(f'{s}: cleaned file does not match audit')
        p=root/'pages'/f'{s}.py'; old=p.read_text()
        if 'Path(path).parent' not in old and 'read_dated_advanced(sport,ROOT)' not in old:
            raise RuntimeError(f'{s}: unexpected source layout')
        new=old.replace('Path(path).parent','ROOT')
        ast.parse(new); changes[p]=new
        advanced=root/f'{s}_provider_stats_reconstructed.csv'
        if not advanced.is_file(): raise RuntimeError(f'Missing {advanced.name}')
        print(f'{s}: {len(a)} audited rows; advanced file present')
    p=root/'scheduled_train.py'; old=p.read_text()
    needle="path=ROOT/f'{sport}_betting_data.csv'"
    replacement="path=ROOT/'phase4_clean_history'/f'{sport}_betting_data.csv'"
    if needle not in old and replacement not in old: raise RuntimeError('Unexpected scheduled_train.py layout')
    new=old.replace(needle,replacement)
    # Refresh audit before every scheduled training invocation, so weekly data is not stale.
    marker='from phase4_integrity_fix import repair\nrepair(ROOT, ROOT/\'phase4_clean_history\')\n'
    if marker not in new:
        anchor='ROOT=Path(__file__).resolve().parent\n'
        if anchor not in new: raise RuntimeError('Unexpected ROOT declaration')
        new=new.replace(anchor,anchor+marker,1)
    ast.parse(new); changes[p]=new
    if apply:
        backup=root/'phase4_integration_backup'; backup.mkdir(exist_ok=True)
        for p,new in changes.items():
            if p.read_text()==new: continue
            dest=backup/p.relative_to(root); dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists(): shutil.copy2(p,dest)
            tmp=p.with_suffix('.integration.tmp'); tmp.write_text(new); os.replace(tmp,p)
        print('Integration applied. Original source backups:',backup)
    else: print('Preflight passed; no source files changed. Run again with --apply.')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent); p.add_argument('--apply',action='store_true'); a=p.parse_args(); main(a.root,a.apply)
