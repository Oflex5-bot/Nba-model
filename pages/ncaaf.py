"""Shared deterministic, pregame-only score model and market math."""
from collections import defaultdict, deque
import re
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from difflib import get_close_matches

SPORTS = {'ncaaf': 'americanfootball_ncaaf'}
COLS=['date','home_team','away_team','home_score','away_score','home_point_spread','over_under','home_money_line','away_money_line','home_point_spread_line','away_point_spread_line','over_line','under_line']
def implied(o):
    o=float(o)
    if not np.isfinite(o) or abs(o)<100: raise ValueError('Invalid American odds')
    return 100/(o+100) if o>0 else -o/(100-o)
def american(p):
    if not 0<p<1: return 'N/A'
    return f'{round(100*(1-p)/p) if p<=.5 else round(-100*p/(1-p)):+d}'
def odds_text(o): return f'{float(o):+g}' if o is not None else 'N/A'
def grade(ev):
    ev=round(ev,10)
    return next((g for t,g in [(10,'A+'),(8,'A'),(6,'A-'),(5,'B+'),(4,'B'),(3,'B-'),(2,'C+'),(1,'C'),(0,'D'),(-2,'D')] if ev>=t),'F') if ev<=0 or ev>=1 else 'C-'
def provisional_grade(ev, disagreement, count):
    g=grade(ev)
    if ev<=0:return g
    if count<4 or disagreement>5 or ev>=30:return 'C-'
    return g if ev<3 else 'C+'

def market_math(prices, probs=None):
    raw=np.array([implied(o) for o in prices]); nv=raw/raw.sum(); rows=[]
    for i,o in enumerate(prices):
        r={'Odds':odds_text(o),'Implied %':100*raw[i],'No-vig %':100*nv[i],'No-vig odds':american(nv[i]),'Vig %':100*(raw.sum()-1),'Hold %':100*(1-1/raw.sum()),'Status':'SKIP'}
        if probs is not None:
            w,l,p=probs[i]; q=w/(w+l) if w+l else np.nan; ev=100*(w*(1/raw[i]-1)-l)
            r.update({'Model win %':100*w,'Model % (no push)':100*q,'Push %':100*p,'Model odds':american(q),'Edge (pp)':100*(q-nv[i]),'EV %':ev,'Grade':grade(ev)})
        else: r.update({k:'N/A' for k in ['Model win %','Model % (no push)','Push %','Model odds','Edge (pp)','EV %','Grade']})
        rows.append(r)
    return rows

def select_play(rows, validated=False):
    for r in rows: r["Status"]="SKIP"
    eligible=[r for r in rows if isinstance(r.get("EV %"),(float,int)) and r["EV %"]>=1 and r["Edge (pp)"]>0]
    if validated and eligible: max(eligible,key=lambda r:r["EV %"])["Status"]="PLAY"
    return rows

def norm(s): return re.sub(r'[^a-z0-9]+',' ',str(s).lower()).strip()
def features(hist,h,a,date):
    out=[]
    for t in (h,a):
        games=hist.get(t,[])
        if len(games)<5:return None
        for n in WINDOWS:
            v=np.array([(x[1],x[2]) for x in list(games)[-n:]])
            out.extend([v[:,0].mean(),v[:,1].mean(),(v[:,0]>v[:,1]).mean()])
        out.append(min(180,(date-games[-1][0]).days))
    return out


ADVANCED = {'ncaaf': [('ncaaf_offense_stats.csv', 'School', ['Pts', 'G', 'Pct', 'Yds', 'Yds.1', 'Yds.2', 'Avg', 'Avg.1', 'Fum', 'Int']), ('ncaaf_defense_stats.csv', 'School', ['Pts', 'G', 'Pct', 'Yds', 'Yds.1', 'Yds.2', 'Avg', 'Avg.1', 'Fum', 'Int'])]}
def advanced_name(s):
    return norm(re.sub(r'\s+NCAA\s*$','',str(s).replace('*',''),flags=re.I))

def read_advanced(sport,root):
    tables=[]
    for filename,team,cols in ADVANCED[sport]:
        d=pd.read_csv(root/filename)
        missing=set([team]+cols)-set(d.columns)
        if missing: raise ValueError(f'{filename}: missing {sorted(missing)}')
        d=d.dropna(subset=[team]).copy(); d['_team']=d[team].map(advanced_name)
        d=d[~d['_team'].duplicated(keep=False)]
        tables.append((d.set_index('_team')[cols].apply(pd.to_numeric,errors='coerce'),cols))
    return tables

def advanced_features(tables,h,a):
    result=[]
    for team in (h,a):
        name=advanced_name(team)
        for table,cols in tables:
            matches=[k for k in table.index if k==name or name.startswith(k+' ') or k.startswith(name+' ')]
            key=name if name in table.index else matches[0] if len(matches)==1 else None
            result.extend(table.loc[key].tolist() if key is not None else [np.nan]*len(cols))
    return result


def quote_features(prices, spread, total):
    try:
        raw=np.array([implied(v) for v in prices]); s=float(spread); t=float(total)
        if not np.isfinite([s,t]).all() or t<=0:return None
        return [raw[0]/raw.sum(),s,t]
    except (ValueError,TypeError):return None

def historical_quote(r):
    return quote_features([r.home_money_line,r.away_money_line],r.home_point_spread,r.over_under)

def book_quote(book,h,a):
    def pair(k,names):
        m=next(m for m in book['markets'] if m['key']==k)
        if len(m['outcomes'])!=2: raise ValueError('Not two-way')
        return [next(o for o in m['outcomes'] if o['name']==n) for n in names]
    q=[np.nan]*3
    try:
        ml=pair('h2h',[h,a]); raw=[implied(o['price']) for o in ml]; q[0]=raw[0]/sum(raw)
    except (StopIteration,KeyError,TypeError,ValueError):pass
    try:
        sp=pair('spreads',[h,a]); p=float(sp[0]['point'])
        if np.isfinite(p) and p==-float(sp[1]['point']):q[1]=p
    except (StopIteration,KeyError,TypeError,ValueError):pass
    try:
        to=pair('totals',['Over','Under']); p=float(to[0]['point'])
        if np.isfinite(p) and p>0 and p==float(to[1]['point']):q[2]=p
    except (StopIteration,KeyError,TypeError,ValueError):pass
    # Market/Hybrid remain unavailable without complete inputs until partial-input models are validated.
    return q if np.isfinite(q).all() else None

def score_draws(mu,res,sport):
    draws=res+mu
    hs=np.maximum(0,np.rint((draws[:,1]+draws[:,0])/2)); aw=np.maximum(0,np.rint((draws[:,1]-draws[:,0])/2))
    if sport!='nfl':
        tie=hs==aw; hs[tie & (draws[:,0]>=0)]+=1; aw[tie & (draws[:,0]<0)]+=1
    return hs-aw,hs+aw,mu


from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

class ScoreEnsemble:
    def __init__(self, models, weights):
        self.models, self.weights = models, np.asarray(weights)
    def predict(self, X):
        return np.column_stack([m.predict(X) for m in self.models]) @ self.weights

def fit_score_ensemble(X, y, dates, sport):
    # Tune only within the training period; calibration and test stay untouched.
    unique = np.unique(dates)
    cutoff = unique[int(len(unique)*.8)]
    early, late = dates < cutoff, dates >= cutoff
    depth = {'nba':3,'ncaab':4,'nfl':2,'ncaaf':3,'nhl':2}[sport]
    def candidates():
        return [XGBRegressor(n_estimators=120,max_depth=depth,learning_rate=.05,reg_lambda=5,n_jobs=2,random_state=42),
                XGBRegressor(n_estimators=200,max_depth=depth+1,learning_rate=.035,reg_lambda=10,n_jobs=2,random_state=42),
                HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,l2_regularization=5,early_stopping=False,random_state=42),
                make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),Ridge(alpha=20))]
    models=candidates()
    if early.sum()<30 or late.sum()<10:
        return ScoreEnsemble([models[0].fit(X,y)],[1.])
    for m in models: m.fit(X[early],y[early])
    P=np.column_stack([m.predict(X[late]) for m in models])
    # Compare single learners and convex blends; choose by validation MAE.
    weights=np.array([[a,b,c,4-a-b-c] for a in range(5) for b in range(5-a) for c in range(5-a-b)],dtype=float)/4
    best=weights[np.argmin(np.abs(P@weights.T-y[late,None]).mean(axis=0))]
    active=np.flatnonzero(best>0); fresh=candidates()
    return ScoreEnsemble([fresh[i].fit(X,y) for i in active],best[active])

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

def calibration_input(p, method):
    p=np.clip(np.asarray(p),1e-6,1-1e-6)
    if method=='beta': return np.column_stack([np.log(p),-np.log1p(-p)])
    return np.log(p/(1-p)).reshape(-1,1)

def apply_calibrator(p, spec):
    method,model=spec
    if method=='raw': return np.asarray(p)
    if method=='isotonic': return model.predict(np.asarray(p))
    return model.predict_proba(calibration_input(p,method))[:,1]

def fit_calibrator(samples):
    if len(samples)<100:return ('raw',None)
    p,y=np.asarray(samples).T; split=int(len(p)*.7)
    if len(np.unique(y[:split]))<2 or len(np.unique(y[split:]))<2:return ('raw',None)
    def fit(method,p,y):
        if method=='raw':return (method,None)
        if method=='isotonic':return (method,IsotonicRegression(out_of_bounds='clip').fit(p,y))
        return (method,LogisticRegression(C=1).fit(calibration_input(p,method),y))
    methods=['raw','platt','beta','isotonic']
    best=min(methods,key=lambda m:np.mean((apply_calibrator(p[split:],fit(m,p[:split],y[:split]))-y[split:])**2))
    return fit(best,p,y)

def market_cases(y,r):
    return [('h2h',0,y[0],[r.home_money_line,r.away_money_line]),('spreads',r.home_point_spread,y[0]+r.home_point_spread,[r.home_point_spread_line,r.away_point_spread_line]),('totals',r.over_under,y[1]-r.over_under,[r.over_line,r.under_line])]

def fit_engines(X,Y,records,sport):
    quotes=[historical_quote(r) for r in records]; valid=np.array([q is not None for q in quotes]); Q=np.array([q if q is not None else [np.nan]*3 for q in quotes]); dates=np.array([r.date for r in records]); unique=np.unique(dates); c1=unique[int(len(unique)*.60)]; cr=unique[int(len(unique)*.75)]; c2=unique[int(len(unique)*.85)]
    base_masks=(dates<c1,(dates>=c1)&(dates<cr),(dates>=cr)&(dates<c2),dates>=c2)
    engines={}; report={}
    for name,Z in [('Independent',X),('Market',Q),('Hybrid',np.column_stack([X,Q]))]:
        fit,cal,pc,test=[m if name=='Independent' else m&valid for m in base_masks]
        if min(fit.sum(),cal.sum(),pc.sum(),test.sum())<30:continue
        models=[fit_score_ensemble(Z[fit],Y[fit,j],dates[fit],sport) for j in range(2)]
        pred=lambda z:np.column_stack([m.predict(z) for m in models]); res=Y[cal]-pred(Z[cal]); tp=pred(Z[test]); actual=Y[test]; rr=np.array(records,dtype=object) if False else [r for r,v in zip(records,test) if v]
        cal_samples={k:[] for k in ('h2h','spreads','totals')}
        for mu,y,r in zip(pred(Z[pc]),Y[pc],[r for r,v in zip(records,pc) if v]):
            draws=score_draws(mu,res,sport)
            for k,point,outcome,odds in market_cases(y,r):
                if not np.isfinite([point,outcome]).all() or outcome==0:continue
                w,l,p=probabilities(draws,k,point)[0]
                if w+l>0:cal_samples[k].append((w/(w+l),float(outcome>0)))
        calibrators={k:fit_calibrator(v) for k,v in cal_samples.items()}
        engines[name]=(models,res,calibrators); stats={'training':int(fit.sum()),'calibration':int(cal.sum()),'test':int(test.sum()),'margin MAE':float(np.abs(tp[:,0]-actual[:,0]).mean()),'total MAE':float(np.abs(tp[:,1]-actual[:,1]).mean())}
        stats['probability calibration']={k:v[0] for k,v in calibrators.items()}; stats['probability calibration games']=int(pc.sum()); samples={k:[] for k in ['h2h','spreads','totals']}; returns={k:[] for k in samples}; raw_samples={k:[] for k in samples}; thresholds={k:{t:[] for t in (1,3,5,10)} for k in samples}
        for mu,y,r in zip(tp,actual,rr):
            draws=score_draws(mu,res,sport)
            for k,point,outcome,odds in [('h2h',0,y[0],[r.home_money_line,r.away_money_line]),('spreads',r.home_point_spread,y[0]+r.home_point_spread,[r.home_point_spread_line,r.away_point_spread_line]),('totals',r.over_under,y[1]-r.over_under,[r.over_line,r.under_line])]:
                if not np.isfinite([point,outcome]).all():continue
                raw=probabilities(draws,k,point); rw,rl,_=raw[0]
                if outcome!=0 and rw+rl>0:raw_samples[k].append((rw/(rw+rl),float(outcome>0)))
                probs=probabilities((*draws,calibrators),k,point); w,l,p=probs[0]
                if outcome!=0 and w+l>0:samples[k].append((w/(w+l),float(outcome>0)))
                try:
                    ev=[v[0]/implied(o)-v[0]-v[1] for v,o in zip(probs,odds)]; i=int(np.argmax(ev))
                    result=0 if outcome==0 else 1/implied(odds[i])-1 if (outcome>0)==(i==0) else -1
                    if ev[i]>=.01:returns[k].append(result)
                    for t,values in thresholds[k].items():
                        if ev[i]>=t/100:values.append(result)
                except (ValueError,TypeError):pass
        for k,vals in samples.items():
            if vals:
                p,y=np.array(vals).T; p=np.clip(p,1e-6,1-1e-6); stats[k]={'Brier (no push)':float(np.mean((p-y)**2)),'log loss (no push)':float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))),'accuracy (no push)':float(np.mean((p>=.5)==y)),'experimental bets':len(returns[k]),'experimental ROI %':float(100*np.mean(returns[k])) if returns[k] else None}
        for k in samples:
            if raw_samples[k]:
                rp,ry=np.array(raw_samples[k]).T; stats[k]['raw Brier']=float(np.mean((rp-ry)**2))
                stats[k]['fixed threshold sensitivity (not tuned on test)']={str(t):{'bets':len(v),'ROI %':float(100*np.mean(v)) if v else None,'max drawdown units':float(np.max(np.maximum.accumulate(np.r_[0,np.cumsum(v)])-np.r_[0,np.cumsum(v)])) if v else None} for t,v in thresholds[k].items()}
        stats['margin ensemble'] = [(type(m).__name__,float(w)) for m,w in zip(models[0].models,models[0].weights)]; stats['total ensemble'] = [(type(m).__name__,float(w)) for m,w in zip(models[1].models,models[1].weights)]; report[name]=stats
    return engines,report

def engine_predictions(bundle,engines,h,a,date,sport,quote):
    if date<=bundle[4]:return {}
    hist=bundle[2]; hh=resolve(h,hist); aa=resolve(a,hist); x=None
    if hh and aa and hh!=aa and all((date-hist[t][-1][0]).days<=300 for t in (hh,aa)):
        x=features(hist,hh,aa,date)
        if x is not None and bundle[5]:x=x+advanced_features(bundle[5],hh,aa)
    out={}
    for name,(models,res,calibrators) in engines.items():
        z=quote if name=='Market' else (x+quote if name=='Hybrid' and x is not None and quote is not None else x if name=='Independent' else None)
        if z is not None:out[name]=(*score_draws(np.array([m.predict(np.array([z]))[0] for m in models]),res,sport),calibrators)
    return out

def train(path, sport=None, snapshot_date=None):
    tables=read_advanced(sport,Path(path).parent) if snapshot_date else []
    cutoff=pd.Timestamp(snapshot_date) if snapshot_date else None
    d=pd.read_csv(path,usecols=COLS);
    canonical={}
    for team in sorted(set(d.home_team.dropna()) | set(d.away_team.dropna())):
        canonical.setdefault(norm(team),team)
    for col in ('home_team','away_team'):
        d[col]=d[col].map(lambda team: canonical.get(norm(team),team) if pd.notna(team) else team)
    d['date']=pd.to_datetime(d.date,errors='coerce'); d=d.dropna(subset=['date','home_team','away_team','home_score','away_score']).sort_values('date'); d=d[(d.home_score>=0)&(d.away_score>=0)].drop_duplicates(['date','home_team','away_team'])
    hist=defaultdict(lambda:deque(maxlen=max(WINDOWS))); X=[]; Y=[]; records=[]
    for date,group in d.groupby('date',sort=True):
        for r in group.itertuples(index=False):
            x=features(hist,r.home_team,r.away_team,date)
            if x is not None:
                if tables:
                    if date<=cutoff: continue
                    extra=advanced_features(tables,r.home_team,r.away_team)
                    if not np.isfinite(extra).any(): continue
                    x=x+extra
                X.append(x); Y.append([r.home_score-r.away_score,r.home_score+r.away_score]); records.append(r)
        for r in group.itertuples(index=False):
            hist[r.home_team].append((date,r.home_score,r.away_score)); hist[r.away_team].append((date,r.away_score,r.home_score))
    if len(X)<300: raise ValueError("Insufficient games after verified advanced-stat snapshot; need at least 300 eligible games.")
    X=np.array(X); Y=np.array(Y); dates=np.array([r.date for r in records]); unique=np.unique(dates); c1=unique[int(len(unique)*.70)]; c2=unique[int(len(unique)*.85)]; fit=dates<c1; cal=(dates>=c1)&(dates<c2); test=dates>=c2
    engines,report=fit_engines(X,Y,records,sport)
    if 'Independent' not in engines: raise ValueError('Insufficient chronological training data')
    models,residual,calibrators=engines['Independent']; metrics=report['Independent']
    return (models,residual,dict(hist),metrics,d.date.max(),tables),engines,report

def resolve(name,hist):
    if name in hist: return name
    n=norm(name)
    keys=defaultdict(list)
    for k in hist: keys[norm(k)].append(k)
    aliases={'uconn':'connecticut','uconn huskies':'connecticut','connecticut huskies':'connecticut','fau':'florida atlantic','fau owls':'florida atlantic','la clippers':'los angeles clippers','la lakers':'los angeles lakers','la kings':'los angeles kings','la rams':'los angeles rams','la chargers':'los angeles chargers','utah mammoth':'utah hockey club','utah hockey club':'utah mammoth','washington commanders':'washington football team','appalachian state':'appalachian st','app state':'appalachian st','nc state':'north carolina state','ole miss':'mississippi','umass':'massachusetts','ucf':'central florida','utsa':'texas san antonio','byu cougars':'byu'}
    # Verified school-name variants; never select a fuzzy or ambiguous match.
    variants = {'tulsa golden hurricane':'tulsa','uconn huskies':'connecticut','florida atlantic owls':'florida atlantic','kennesaw state owls':'kennesaw state','app state':'appalachian st','appalachian state':'appalachian st','nc state':'north carolina state','ole miss':'mississippi','ucf':'central florida','utsa':'texas san antonio','umass':'massachusetts','miami fl':'miami florida','miami oh':'miami ohio','san jose state':'san jose st','sam houston':'sam houston state','fiu':'florida international','uab':'alabama birmingham','utep':'texas el paso','unlv':'nevada las vegas','lsu':'louisiana state','smu':'southern methodist','tcu':'texas christian','usc':'southern california'}
    aliases.update(variants)
    def forms(base):
        result={base, aliases.get(base,base)}
        result.update(k for k,v in aliases.items() if v==base)
        for x in list(result):
            if x.endswith(' state'): result.add(x[:-6]+' st')
            if x.endswith(' st'): result.add(x[:-3]+' state')
        return result
    def unique(k):
        return keys[k][0] if len(keys.get(k,[]))==1 else None
    if n in keys: return unique(n)
    direct={k for form in forms(n) for k in keys.get(form,[])}
    if direct: return next(iter(direct)) if len(direct)==1 else None
    # Strip only recognized mascot suffixes, never arbitrary words or fuzzy guesses.
    mascots=('golden hurricane','hurricane','fighting blue hens','fighting leathernecks','leathernecks','fighting saints','fighting knights','fighting bees','fighting scots','fighting owls','fighting bulldogs','fighting eagles','fighting tigers','fighting bears','fighting lions','fighting panthers','fighting cardinals','fighting falcons','fighting hornets','hornets','mountain hawks','mountain lions','red foxes','purple aces','blue raiders','golden lions','golden hurricanes','golden tornadoes','dutchmen','fighting dutchmen','red wolves','blue demons','bearcats','huskies','owls','bulldogs','jaguars','crimson tide','buckeyes','wolverines','spartans','wildcats','tigers','bears','eagles','cougars','panthers','lions','knights','golden knights','golden bears','golden gophers','fighting irish','nittany lions','sun devils','red raiders','horned frogs','yellow jackets','blue devils','tar heels','wolfpack','mountaineers','rebels','minutemen','roadrunners','aggies','broncos','cardinals','falcons','rockets','bobcats','rams','buffaloes','utes','ducks','beavers','trojans','bruins','seminoles','gators','hurricanes','volunteers','commodores','razorbacks','sooners','cowboys','jayhawks','cyclones','boilermakers','hoosiers','hawkeyes','badgers','terrapins','scarlet knights','demon deacons','cavaliers','hokies','orange','golden flashes','zips','thundering herd','hilltoppers','mean green','raging cajuns','ragin cajuns','chanticleers','monarchs','pirates','mustangs','green wave','bearcats','bulls','blazers','rainbow warriors','aztecs','lobos','wolf pack','spartans','fighting illini','redhawks','chippewas','golden eagles','black knights','midshipmen','paladins','catamounts','blue hens','penguins','salukis','jackrabbits','bison','grizzlies','redbirds','sycamores','colonels','governors','mocs','keydets','spiders','tribe','crusaders','terriers','big red','quakers','princeton tigers','dolphins','seawolves','great danes','phoenix','titans','matadors','anteaters','gauchos','highlanders','49ers','explorers','friars','musketeers','bluejays','shockers','gaels','dons','pilots','toreros','waves','zags','billikens','bonnies','ramblers','flyers','patriots','revolutionaries','hoyas','red storm','peacocks','jaspers','broncs','stags','saints','purple eagles','golden griffins','bearkats','lumberjacks','thunderbirds','trailblazers','lopes','vaqueros','islanders','privateers','demons','warhawks','trojans','aces','racers','bruins','bisons','hatters','ospreys','dolphins','flames','camels','fighting camels','buccaneers','blue hose','running bulldogs','retrievers','river hawks','black bears','seahawks','dragons','pride','fighting hawks')
    candidates=set()
    for mascot in mascots:
        if n.endswith(' '+mascot):
            base=n[:-len(mascot)-1]
            for form in forms(base): candidates.update(keys.get(form,[]))
    return next(iter(candidates)) if len(candidates)==1 else None

def audit_team_names(names, hist):
    return [{'API team': name, 'Historical team': resolve(name,hist) or 'UNMATCHED / AMBIGUOUS'} for name in sorted(set(names))]

def prediction_issue(bundle,h,a,date):
    hist=bundle[2]; last=bundle[4]; missing=[t for t in (h,a) if resolve(t,hist) is None]
    if missing:return 'Unmatched or ambiguous team: '+', '.join(missing)
    hh,aa=resolve(h,hist),resolve(a,hist)
    if hh==aa:return 'Both teams map to the same historical team.'
    if date<=last:return f'Game date is not after historical cutoff ({last.date()}).'
    for t in (hh,aa):
        if len(hist[t])<5:return f'Insufficient history for {t}: fewer than five games.'
        if (date-hist[t][-1][0]).days>300:return f'Stale history for {t}: last game {hist[t][-1][0].date()}.'
    return 'Required model features unavailable; check advanced statistics coverage.'

def predict(bundle,h,a,date,sport):
    models,res,hist,metrics,last,tables=bundle; h=resolve(h,hist); a=resolve(a,hist)
    if not h or not a or h==a:return None
    if date<=last:return None
    if any((date-hist[t][-1][0]).days>300 for t in (h,a)):return None
    x=features(hist,h,a,date)
    if x is None:return None
    if tables:
        extra=advanced_features(tables,h,a)
        if not np.isfinite(extra).any(): return None
        x=x+extra
    mu=np.array([m.predict(np.asarray([x]))[0] for m in models]); draws=res+mu
    # Reconstruct integer scores; enforce nonnegative scores and no final ties except NFL.
    hs=np.maximum(0,np.rint((draws[:,1]+draws[:,0])/2)); aw=np.maximum(0,np.rint((draws[:,1]-draws[:,0])/2))
    if sport!='nfl':
        tie=hs==aw; hs[tie & (draws[:,0]>=0)]+=1; aw[tie & (draws[:,0]<0)]+=1
    return hs-aw,hs+aw,mu

def probabilities(pred,key,point=0):
    if pred is None:return None
    margin,total,_=pred[:3]; v=margin if key=='h2h' else margin+point if key=='spreads' else total-point
    w=float(np.mean(v>0)); l=float(np.mean(v<0)); p=float(np.mean(v==0)); 
    if len(pred)>3 and w+l>0:
        q=float(np.clip(apply_calibrator([w/(w+l)],pred[3].get(key,('raw',None)))[0],1e-6,1-1e-6)); w,l=(1-p)*q,(1-p)*(1-q)
    return [(w,l,p),(l,w,p)]

WINDOWS=(5, 8, 12)
import os
from pathlib import Path
from datetime import datetime,timezone,timedelta
import pandas as pd
import requests
import streamlit as st

ROOT=Path(__file__).resolve().parent.parent
@st.cache_resource
def load_model(path,mtime,sport,snapshot_date,advanced_mtimes): return train(path,sport,snapshot_date)
@st.cache_data(ttl=60,show_spinner=False)
def fetch(sport,key,historical=False):
    base='https://api.the-odds-api.com/v4/'+('historical/' if historical else '')+'sports/'+sport+'/odds/'
    params=dict(apiKey=key,regions='us',markets='h2h,spreads,totals',oddsFormat='american')
    if historical:params['date']=(datetime.now(timezone.utc)-timedelta(hours=24)).strftime('%Y-%m-%dT%H:%M:%SZ')
    try:
        r=requests.get(base,params=params,timeout=20)
        if r.status_code!=200:return [],None,f'API HTTP {r.status_code}'
        data=r.json(); return (data.get('data',[]),data.get('timestamp'),None) if historical else (data,None,None)
    except (requests.RequestException,ValueError):return [],None,'Odds API unavailable'
@st.cache_data(ttl=60,show_spinner=False)
def fetch_scores(sport,key):
    try:
        r=requests.get(f'https://api.the-odds-api.com/v4/sports/{sport}/scores/',params={'apiKey':key,'daysFrom':1},timeout=20)
        r.raise_for_status()
        return {g['id']:g for g in r.json()},None
    except (requests.RequestException,ValueError,TypeError,KeyError):
        return {},'Score feed unavailable; started events are not confirmed in play.'

def consensus(game, excluded, market, names, point):
    refs=[]
    seen=set(); now=pd.Timestamp.now(tz='UTC')
    started=pd.Timestamp(game['commence_time'])<=now if game.get('commence_time') else False
    for b in game.get('bookmakers',[]):
        if b['key']==excluded or b['key'] in seen: continue
        seen.add(b['key'])
        m=next((m for m in b.get('markets',[]) if m['key']==market),{})
        outcomes=[next((o for o in m.get('outcomes',[]) if o['name']==n),None) for n in names]
        if any(o is None for o in outcomes) or len(m.get('outcomes',[]))!=2: continue
        if market!='h2h' and (outcomes[0].get('point')!=point or outcomes[1].get('point')!=(-point if market=='spreads' else point)): continue
        try:
            stamp=pd.to_datetime(m.get('last_update') or b.get('last_update'),utc=True,errors='coerce')
            if pd.isna(stamp) or not 0 <= (now-stamp).total_seconds() <= (180 if started else 900):continue
            raw=np.array([implied(o['price']) for o in outcomes]); refs.append(raw/raw.sum())
        except (ValueError,TypeError,KeyError): continue
    return refs

def movement(game, book, market, outcome, stamp):
    # Session history is observed quotes, not verified opening odds.
    store=st.session_state.setdefault('quote_history', {})
    ident=(game,book,market,outcome['name'])
    history=store.setdefault(ident,[])
    current=(stamp, float(outcome['price']), outcome.get('point'))
    if not history or history[-1][1:]!=current[1:]:
        history.append(current)
        if len(history)>500: history.pop(1)
    first=history[0]; prev=history[-2] if len(history)>1 else None
    return {'First seen odds':odds_text(first[1]),'Previous odds':odds_text(prev[1]) if prev else 'N/A',
            'First seen line':first[2] if first[2] is not None else 'N/A',
            'Previous line':prev[2] if prev and prev[2] is not None else 'N/A',
            'Current line':current[2] if current[2] is not None else 'N/A',
            'Live price change (pp)':100*(implied(current[1])-implied(prev[1])) if prev else 'N/A',
            'Live point change':current[2]-prev[2] if prev and current[2] is not None and prev[2] is not None else 'N/A',
            'Quote time':stamp,'First seen time':first[0]}

import math

def agreement_fields(row):
    names = ('Independent', 'Market', 'Hybrid', 'Consensus')
    def valid(v):
        return isinstance(v, (int, float)) and math.isfinite(v)
    vals = [row.get(n+' %') for n in names if valid(row.get(n+' %'))]
    evs = [row.get(n+' EV %') for n in names if valid(row.get(n+' EV %'))]
    gap = max(vals)-min(vals) if len(vals)>=2 else None
    labels = [(3,'🟢 Strong agreement'),(5,'🟢 Good agreement'),(10,'🟡 Moderate disagreement'),(15,'🟠 High disagreement'),(20,'🔴 Very high disagreement'),(float('inf'),'🔴 Extreme disagreement')]
    status = next(label for limit,label in labels if gap<=limit) if gap is not None else '⚪ Insufficient models'
    if len(vals)<4: status += f' ({len(vals)}/4 available)'
    ev_status = ('⚪ Insufficient EV estimates' if len(evs)<2 else '🟢 All positive' if all(v>0 for v in evs) else '🔴 All negative' if all(v<0 for v in evs) else '⚪ All break-even' if all(v==0 for v in evs) else '🟡 Mixed / break-even')
    return {'Model agreement':status,'All-model gap (pp)':gap if gap is not None else 'N/A','EV agreement':ev_status+f' ({len(evs)}/4 available)'}

def display_market(frame, label):
    cols=['Side','Book','Odds','Current line','Implied %','Vig %','Hold %','No-vig %','No-vig odds','Model % (no push)','Model odds','EV %','Grade','Independent %','Market %','Hybrid %','Consensus %','Independent EV %','Market EV %','Hybrid EV %','Consensus EV %','Consensus grade','Model agreement','All-model gap (pp)','EV agreement','Extreme model EV flag']
    st.caption("Agreement is descriptive, not validated confidence. Missing models are counted explicitly; shared inputs mean estimates are not independent.")
    st.dataframe(frame[[c for c in cols if c in frame]].round(2),hide_index=True,use_container_width=True)
    with st.expander(label+' — live line movement',expanded=True):
        cols=['Side','Book','First seen odds','Previous odds','Odds','First seen line','Previous line','Current line','Live point change','Live price change (pp)','Quote time','First seen time','Prior odds','Prior line','Line movement','Price movement (pp)','Snapshot']
        st.dataframe(frame[[c for c in cols if c in frame]].round(2),hide_index=True,use_container_width=True)
    with st.expander(label+' — all model details'):
        st.dataframe(frame.round(2),hide_index=True,use_container_width=True)

def render(sport):
    st.set_page_config(page_title=sport.upper()+' Predictions',layout='wide')
    refresh=st.sidebar.checkbox('Auto refresh every 60 seconds',value=False)
    if refresh and hasattr(st,'fragment'):
        st.fragment(run_every=60)(_render_body)(sport)
    else:
        _render_body(sport)

def _render_body(sport):
    st.title(sport.upper()+' Predictions')
    path=ROOT/f'{sport}_betting_data.csv'
    if not path.exists():st.error('No CSV data found.');return
    snapshot=os.getenv(sport.upper()+'_ADVANCED_AS_OF','').strip() or None
    try:
        mtimes=tuple((name,(ROOT/name).stat().st_mtime) for name,_,_ in ADVANCED[sport]) if snapshot else ()
        bundle,engines,report=load_model(str(path),path.stat().st_mtime,sport,snapshot,mtimes)
    except (ValueError,OSError) as exc:
        st.warning(f'Advanced model unavailable: {exc}. Using historical baseline.')
        bundle,engines,report=load_model(str(path),path.stat().st_mtime,sport,None,())
    st.caption('Advanced CSV features active' if bundle[-1] else 'Advanced CSV features inactive: verified snapshot date and sufficient subsequent historical games required.')
    st.caption(f'Historical results through {bundle[-2].date()}. Experimental validation-selected score ensemble (XGBoost, histogram boosting, ridge); no live injuries or roster updates. PLAY disabled until independently validated.')
    with st.expander('Chronological holdout results'):
        st.json(bundle[3]); st.json(report)
    st.caption('Market and Hybrid use historical quoted ML, spread and total; quote timing is unverified. Residuals and probability calibration use separate chronological periods; raw, Platt, beta and isotonic calibration compete on validation Brier score; ROI is exploratory, not validated. Opening movement and consensus are not training inputs.')
    active=st.selectbox('Primary pregame model',['Hybrid','Independent','Market'])
    key=os.getenv('ODDS_API_KEY','')
    try:key=st.secrets.get('ODDS_API_KEY',key)
    except Exception:pass
    st.header("Pregame and In-Play Games")
    if not key:st.warning('Set ODDS_API_KEY to retrieve live odds.');return
    games,_,err=fetch(SPORTS[sport],key)
    if err:st.warning(err);return
    with st.expander('Team-name audit — all games returned by Odds API',expanded=True):
        audit=audit_team_names([g[k] for g in games for k in ('home_team','away_team')],bundle[2])
        st.write(f"Matched {sum(x['Historical team'] != 'UNMATCHED / AMBIGUOUS' for x in audit)} of {len(audit)} API teams")
        st.dataframe(pd.DataFrame(audit),hide_index=True)
        if any(x['Historical team']=='UNMATCHED / AMBIGUOUS' for x in audit):st.error('Team audit failed: unresolved names must be reviewed; no guessed match.')
        elif audit:st.success('All team names in this API response resolved. Identity still requires alias review.')
        else:st.warning('No API teams returned; audit not verified.')
    historical,stamp,err=fetch(SPORTS[sport],key,True) if st.checkbox('Show 24-hour historical snapshot',value=False) else ([],None,None)
    if err:st.warning(err)
    old={g['id']:g for g in historical}; books=sorted({b['key'] for g in games for b in g.get('bookmakers',[])})
    if not books:st.warning('No live odds.');return
    book=st.selectbox('Sportsbook',books+['All sportsbooks']); rankings=[]
    st.caption('Live movement compares successive observed quotes in this browser session; first seen is not opening. Optional 24-hour snapshot is separate.')
    st.caption('Positive model grades are provisional and capped until validation; EV-only grades remain in details.')
    st.caption('Consensus excludes the evaluated sportsbook, uses identical lines and fresh quotes (3 minutes live, 15 minutes pregame). Grades are provisional. Push-adjusted consensus EV uses the selected model push estimate when available. Live EV is market-based, not independent XGBoost. No PLAY signals until validated.')
    mode=st.radio('Game status',['All','Pregame','In-play / started'],horizontal=True)
    scores,score_error=fetch_scores(SPORTS[sport],key)
    if score_error: st.warning(score_error)
    if st.button('Refresh odds and scores'):
        fetch.clear(); fetch_scores.clear(); st.rerun()
    now=pd.Timestamp.now(tz='UTC')
    shown=0
    for g in games:
        score=scores.get(g['id'],{})
        if score.get('completed') is True: continue
        started=pd.Timestamp(g['commence_time']) <= now
        if mode=='Pregame' and started: continue
        if mode=='In-play / started' and not started: continue
        shown+=1
        date=pd.Timestamp(g['commence_time']).tz_convert('America/New_York').tz_localize(None).normalize(); h=g['home_team']; a=g['away_team']; st.subheader(f'{a} @ {h}'); st.caption(g['commence_time']+' UTC timestamp')
        st.caption(('IN PLAY (score feed)' if score.get('scores') and started else 'STARTED — live status unconfirmed') if started else 'PREGAME')
        if started:
            values={x.get('name'):x.get('score') for x in (score.get('scores') or [])}
            st.write(f"Score: {a} {values.get(a,'N/A')} — {h} {values.get(h,'N/A')}")
            st.caption(f"Score updated: {score.get('last_update') or 'N/A'}")
            st.info('Live market-consensus EV is shown when at least three other books quote the same line. Independent in-game XGBoost remains unavailable.')
        pred=None if started else predict(bundle,h,a,date,sport)
        if pred is None and not started:st.warning('Model N/A: '+prediction_issue(bundle,h,a,date))
        elif pred is not None:st.write(f'Projected margin (home): {pred[2][0]:.2f} | Projected total: {pred[2][1]:.2f}')
        game_rows=[]
        for b in g.get('bookmakers',[]):
            selected=b['key']
            predictions={} if started else engine_predictions(bundle,engines,h,a,date,sport,book_quote(b,h,a))
            if pred is not None and 'Independent' not in predictions: predictions['Independent']=(*pred,engines['Independent'][2])
            primary=predictions.get(active)
            if book!='All sportsbooks' and selected!=book: continue
            if not started and primary is None: st.caption(f'{selected}: {active} unavailable — '+('complete paired ML/spread/total required' if active in ('Market','Hybrid') and book_quote(b,h,a) is None else 'historical team/date coverage or model training unavailable'))
            
            ob=next((b for b in old.get(g['id'],{}).get('bookmakers',[]) if b['key']==selected),{})
            for key,label in [('h2h','Moneyline'),('spreads','Puckline' if sport=='nhl' else 'Spread'),('totals','Total')]:
                m=next((m for m in b['markets'] if m['key']==key),{}); names=[h,a] if key!='totals' else ['Over','Under']; outcomes=[next((o for o in m.get('outcomes',[]) if o['name']==n),None) for n in names]
                if any(o is None for o in outcomes) or len(m.get('outcomes',[]))!=2:continue
                p=outcomes[0].get('point',0)
                if key!='h2h' and (outcomes[1].get('point')!=(-p if key=='spreads' else p)):continue
                try:rows=market_math([o['price'] for o in outcomes],probabilities(primary,key,p))
                except ValueError:st.caption('Invalid odds');continue
                rows=select_play(rows, validated=False)
                refs=consensus(g,selected,key,names,p)
                for i,r in enumerate(rows):
                    r['Book']=selected
                    for model_name in ['Independent','Market','Hybrid']:
                        pp=probabilities(predictions.get(model_name, pred if model_name=='Independent' else None),key,p)
                        if pp is None:
                            r[model_name+' %']='N/A'; r[model_name+' EV %']='N/A'; r[model_name+' fair odds']='N/A'
                        else:
                            w,l,push=pp[i]; q=w/(w+l) if w+l else np.nan
                            r[model_name+' %']=100*q; r[model_name+' EV %']=100*(w/implied(outcomes[i]['price'])-w-l); r[model_name+' fair odds']=american(q)
                    vals=[r[n+' %'] for n in ['Independent','Market','Hybrid'] if isinstance(r[n+' %'],(float,int))]
                    r['Model disagreement (pp)']=max(vals)-min(vals) if len(vals)>1 else 'N/A'
                    r['EV-only grade']=r['Grade']
                    if isinstance(r['EV %'],(int,float)) and r['EV %']>0:
                        # Conservative cap until out-of-sample profitability and calibration are established.
                        if r['Grade'] in ('A+','A','A-','B+','B','B-'):r['Grade']='C+'
                        if len(vals)<2 or max(vals)-min(vals)>5 or r['EV %']>=30:r['Grade']='C-'
                    r['Grade basis']='Provisional; positive grades capped for unvalidated models' if not started else 'No live XGBoost'
                    r['Consensus books']=len(refs)
                    r['Consensus %']=100*float(np.median([v[i] for v in refs])) if len(refs)>=3 else 'N/A'
                    conditional=100*(r['Consensus %']/100/implied(outcomes[i]['price'])-1) if len(refs)>=3 else 'N/A'
                    r['Consensus EV (conditional) %']=conditional
                    r['Consensus disagreement (pp)']=100*float(np.ptp([v[i] for v in refs])) if len(refs)>=3 else 'N/A'
                    push_possible=(key=='h2h' and sport=='nfl') or (key!='h2h' and float(p).is_integer())
                    adjusted='N/A' if push_possible else conditional
                    if push_possible and primary is not None and len(refs)>=3:
                        push=probabilities(primary,key,p)[i][2]
                        adjusted=conditional*(1-push)
                    r['Consensus EV (push adjusted) %']=adjusted
                    r['Consensus EV %']=adjusted
                    r['Consensus EV basis']='Model-estimated push adjustment' if push_possible and isinstance(adjusted,(int,float)) else 'No push possible' if not push_possible and len(refs)>=3 else 'Push probability unavailable' if len(refs)>=3 else 'Insufficient eligible books'
                    r['Consensus EV-only grade']=grade(adjusted) if isinstance(adjusted,(int,float)) else 'N/A'
                    r['Consensus grade']=provisional_grade(adjusted,r['Consensus disagreement (pp)'],len(refs)) if isinstance(adjusted,(int,float)) else 'N/A'
                    r.update(agreement_fields(r))
                    warnings=[]
                    if isinstance(r['EV %'],(int,float)) and abs(r['EV %'])>=30: warnings.append('Extreme EV (absolute EV ≥30%)')
                    if isinstance(r['All-model gap (pp)'],(int,float)) and r['All-model gap (pp)']>10: warnings.append('High model disagreement (>10 pp)')
                    r['Extreme model EV flag']='REVIEW — '+ '; '.join(warnings) if warnings else ''
                om=next((m for m in ob.get('markets',[]) if m['key']==key),{})
                for o,r in zip(outcomes,rows):
                    r.update(movement(g['id'],selected,key,o,m.get('last_update') or b.get('last_update') or now.isoformat()))
                    r['Side']=o['name']+(f" {o['point']:+g}" if key=='spreads' else f" {o['point']:g}" if key=='totals' else '')
                    oo=next((x for x in om.get('outcomes',[]) if x['name']==o['name']),{}); r['Prior odds']=odds_text(oo.get('price')); r['Prior line']=oo.get('point','N/A'); r['Line movement']=f"{o['point']-oo['point']:+g}" if 'point' in o and 'point' in oo else 'N/A'; r['Price movement (pp)']=100*(implied(o['price'])-implied(oo['price'])) if oo.get('price') else 'N/A'; r['Snapshot']=stamp or 'N/A'; rankings.append(dict(r,Game=f'{a} @ {h}',Market=label))
                game_rows.extend(dict(r,Market=label) for r in rows)
        if game_rows:
            frame=pd.DataFrame(game_rows)
            labels=['Moneyline','Puckline' if sport=='nhl' else 'Spread','Total']
            for label,tab in zip(labels,st.tabs(labels)):
                with tab:
                    subset=frame[frame['Market']==label]
                    if subset.empty: st.info('No paired market available.')
                    else: display_market(subset,label)
        st.divider()
    if not shown: st.info('No matching events with available odds.')
    st.header('Experimental pregame EV rankings — '+active)
    for label in ['Moneyline','Puckline' if sport=='nhl' else 'Spread','Total','Overall']:
        st.subheader(label); r=[x for x in rankings if isinstance(x['EV %'],(float,int)) and (label=='Overall' or x['Market']==label)]; st.dataframe(pd.DataFrame(sorted(r,key=lambda x:x['EV %'],reverse=True)).reindex(columns=['Game','Market','Side','Book','Odds','No-vig %','Model % (no push)','EV %','Grade','Model agreement','All-model gap (pp)','EV agreement']).round(2),hide_index=True,use_container_width=True)

    st.header('Market-consensus EV rankings (pregame and live; push adjusted where supported)')
    for label in ['Moneyline','Puckline' if sport=='nhl' else 'Spread','Total','Overall']:
        st.subheader(label)
        r=[x for x in rankings if isinstance(x.get('Consensus EV %'),(float,int)) and (label=='Overall' or x['Market']==label)]
        st.dataframe(pd.DataFrame(sorted(r,key=lambda x:x['Consensus EV %'],reverse=True)).reindex(columns=['Game','Market','Side','Book','Odds','No-vig %','Consensus %','Consensus EV %','Consensus grade','Model agreement','All-model gap (pp)','EV agreement','Extreme model EV flag']).round(2),hide_index=True,use_container_width=True)

if __name__ == "__main__":
    render('ncaaf')
