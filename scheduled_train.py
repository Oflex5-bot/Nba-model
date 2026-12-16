import importlib, json, os, hashlib, sys
from pathlib import Path
import joblib
ROOT=Path(__file__).resolve().parent
from phase4_integrity_fix import repair
repair(ROOT, ROOT/'phase4_clean_history')
for sport in sys.argv[1:] or ['nfl','nhl','ncaaf','ncaab','nba']:
    m=importlib.import_module('pages.'+sport); path=ROOT/'phase4_clean_history'/f'{sport}_betting_data.csv'
    snapshot=os.getenv(sport.upper()+'_ADVANCED_AS_OF','').strip() or None
    result=m.train(path,sport,snapshot)
    out=ROOT/'trained_models'/f'{sport}.joblib';out.parent.mkdir(exist_ok=True)
    tmp=out.with_suffix('.tmp');joblib.dump({'result':result,'code':hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest(),'snapshot':snapshot},tmp,compress=3)
    if tmp.stat().st_size>90_000_000:tmp.unlink();raise RuntimeError('Model exceeds Git file limit')
    os.replace(tmp,out)
    (out.parent/f'{sport}_report.json').write_text(json.dumps(result[2],indent=2,default=str))
    print(sport,'trained',flush=True)
