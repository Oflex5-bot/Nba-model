"""Patch sport-specific coverage reporting, preserving model inputs and originals."""
from pathlib import Path
import argparse, shutil, ast, json, zipfile
ROOT=Path(__file__).resolve().parent
SPORTS=('nfl','nhl','ncaaf','ncaab','nba')
FIELDS=['offensive_efficiency','defensive_efficiency','team_rating','strength_of_schedule','pace','epa_offense','epa_defense','expected_goals_for','expected_goals_against','player_impact','injury_impact','lineup_impact','roster_change']
MARKER='# PHASE7_APPLICABLE_COVERAGE'

def patch(source):
    if MARKER in source: return source
    anchor="    coverage['provider_fit_games_with_data']=int(np.isfinite(provider_fit).any(axis=1).sum())"
    if source.count(anchor)!=1: raise ValueError('Unexpected training source; refusing to patch')
    addition='''
    # PHASE7_APPLICABLE_COVERAGE
    fields=coverage['provider_fields']
    applicable=[f for f in fields if not ((f.startswith('epa_') and sport not in ('nfl','ncaaf')) or (f.startswith('expected_goals_') and sport!='nhl'))]
    positions=[i for i,f in enumerate(fields+fields) if f in applicable]
    if provider_fit.shape[1]!=2*len(fields):
        raise ValueError('Unexpected provider feature layout')
    coverage['applicable_provider_fields']=applicable
    coverage['provider_fit_applicable_nonmissing_fraction']=float(np.isfinite(provider_fit[:,positions]).mean())
    coverage['provider_fit_field_coverage']={f:float(np.isfinite(provider_fit[:,[i,i+len(fields)]]).mean()) for i,f in enumerate(fields) if f in applicable}
    coverage['provider_fit_unavailable_applicable_fields']=[f for f,v in coverage['provider_fit_field_coverage'].items() if v==0]
'''
    result=source.replace(anchor,anchor+addition)
    ast.parse(result)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');a=p.parse_args()
    changes={}; report={}
    for sport in SPORTS:
        path=ROOT/'pages'/f'{sport}.py'; original=path.read_text(); new=patch(original); compile(new,str(path),'exec'); changes[path]=new
        report[sport]={'syntax':'passed','changed':new!=original,'applied':a.apply}
    if a.apply:
        backup=ROOT/'phase7_source_backup';backup.mkdir(exist_ok=True)
        for path,new in changes.items():
            if path.read_text()!=new:
                dest=backup/path.name
                if not dest.exists(): shutil.copy2(path,dest)
                temp=path.with_suffix('.phase7.tmp');temp.write_text(new);temp.replace(path)
    with zipfile.ZipFile(ROOT/'phase7_coverage_report.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('coverage_patch_status.json',json.dumps(report,indent=2))
        for path in changes:z.write(path,'pages/'+path.name)
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
